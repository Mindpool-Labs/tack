//! Bounded static-prefix snapshot cache with deterministic least-recently-used eviction.
use super::{digest, error};
use serde::Serialize;
use std::collections::BTreeMap;
use tack_core::ValidationError;

pub const DEFAULT_MAX_PREFIX_ENTRIES: usize = 8;
/// Explicit default byte cap for all retained prefix snapshots together.
pub const DEFAULT_MAX_PREFIX_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_PREFIX_ENTRIES: usize = 64;
const MAX_PREFIX_BYTES: u64 = 64 * 1024 * 1024 * 1024;
pub const PREFIX_TOKEN_IDS_FORMAT: &str = "tack-prefix-token-ids-v1";

/// Digest of the exact prefix token IDs as little-endian u32 values.
pub fn prefix_token_ids_sha256(ids: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(PREFIX_TOKEN_IDS_FORMAT.len() + 1 + ids.len() * 4);
    bytes.extend_from_slice(PREFIX_TOKEN_IDS_FORMAT.as_bytes());
    bytes.push(b'\n');
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    digest(&bytes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PrefixCacheLimits {
    /// Zero disables retention; every prefix is then recomputed.
    pub max_entries: usize,
    /// Byte accounting is u64 so the cap is portable to 32-bit targets.
    pub max_bytes: u64,
}

impl Default for PrefixCacheLimits {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_PREFIX_ENTRIES,
            max_bytes: DEFAULT_MAX_PREFIX_BYTES,
        }
    }
}

impl PrefixCacheLimits {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.max_entries > MAX_PREFIX_ENTRIES
            || self.max_bytes > MAX_PREFIX_BYTES
            || (self.max_entries > 0 && self.max_bytes == 0)
        {
            return Err(error(
                "prefix cache needs 0..64 entries and a 1..64 GiB byte cap",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PrefixKey {
    pub model_identity: String,
    pub input_format: String,
    pub prefix_token_ids_sha256: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
    pub evictions: u64,
    /// Snapshots larger than the byte cap, or offered while retention is disabled.
    pub rejected: u64,
    pub entries: usize,
    pub bytes: u64,
}

struct Entry<V> {
    value: V,
    bytes: u64,
    last_used: u64,
}

/// Values are immutable once inserted. Eviction order depends only on the call order.
pub struct PrefixCache<V> {
    limits: PrefixCacheLimits,
    entries: BTreeMap<PrefixKey, Entry<V>>,
    clock: u64,
    stats: PrefixCacheStats,
}

impl<V> PrefixCache<V> {
    pub fn new(limits: PrefixCacheLimits) -> Result<Self, ValidationError> {
        limits.validate()?;
        Ok(Self {
            limits,
            entries: BTreeMap::new(),
            clock: 0,
            stats: PrefixCacheStats::default(),
        })
    }

    pub fn limits(&self) -> PrefixCacheLimits {
        self.limits
    }

    pub fn stats(&self) -> PrefixCacheStats {
        self.stats
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    pub fn get(&mut self, key: &PrefixKey) -> Option<&V> {
        let now = self.tick();
        match self.entries.get_mut(key) {
            Some(entry) => {
                self.stats.hits += 1;
                entry.last_used = now;
                Some(&entry.value)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    pub fn contains(&self, key: &PrefixKey) -> bool {
        self.entries.contains_key(key)
    }

    /// True when a snapshot of `bytes` could be retained under the current limits.
    pub fn can_admit(&self, bytes: u64) -> bool {
        self.limits.max_entries > 0 && bytes <= self.limits.max_bytes
    }

    /// Insert or replace one snapshot. Returns false when the snapshot cannot be retained.
    pub fn insert(&mut self, key: PrefixKey, value: V, bytes: u64) -> bool {
        self.insert_with(key, bytes, || value)
    }

    /// As `insert`, but builds the value only after admission and eviction. A rejected
    /// snapshot never calls `make`, and evicted entries are dropped before `make` runs, so
    /// peak retention never exceeds the limits plus the one value under construction.
    pub fn insert_with(&mut self, key: PrefixKey, bytes: u64, make: impl FnOnce() -> V) -> bool {
        if !self.can_admit(bytes) {
            self.stats.rejected += 1;
            return false;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.stats.bytes -= old.bytes;
        }
        while self.entries.len() >= self.limits.max_entries
            || self.stats.bytes + bytes > self.limits.max_bytes
        {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone())
                .expect("a nonempty cache exceeds its limits");
            let entry = self.entries.remove(&oldest).expect("oldest entry exists");
            self.stats.bytes -= entry.bytes;
            self.stats.evictions += 1;
        }
        self.stats.entries = self.entries.len();
        let value = make();
        let now = self.tick();
        self.entries.insert(
            key,
            Entry {
                value,
                bytes,
                last_used: now,
            },
        );
        self.stats.bytes += bytes;
        self.stats.insertions += 1;
        self.stats.entries = self.entries.len();
        true
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.stats.entries = 0;
        self.stats.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(name: &str) -> PrefixKey {
        PrefixKey {
            model_identity: "model".into(),
            input_format: super::super::INPUT_FORMAT_V2.into(),
            prefix_token_ids_sha256: prefix_token_ids_sha256(
                name.as_bytes()
                    .iter()
                    .map(|b| *b as u32)
                    .collect::<Vec<_>>()
                    .as_slice(),
            ),
        }
    }

    #[test]
    fn token_digest_is_stable_and_order_sensitive() {
        assert_eq!(
            prefix_token_ids_sha256(&[1, 2, 3]),
            "55bb63285368d2c0346b037f64200c80262be9c1c302702b595603c93351f25e"
        );
        assert_ne!(
            prefix_token_ids_sha256(&[1, 2, 3]),
            prefix_token_ids_sha256(&[3, 2, 1])
        );
        assert_ne!(prefix_token_ids_sha256(&[]), prefix_token_ids_sha256(&[0]));
    }

    #[test]
    fn default_limits_are_eight_entries_and_an_explicit_byte_cap() {
        let limits = PrefixCacheLimits::default();
        assert_eq!(limits.max_entries, 8);
        assert_eq!(limits.max_bytes, 2 << 30);
        for invalid in [
            PrefixCacheLimits {
                max_entries: 65,
                max_bytes: 1,
            },
            PrefixCacheLimits {
                max_entries: 1,
                max_bytes: 0,
            },
            PrefixCacheLimits {
                max_entries: 1,
                max_bytes: MAX_PREFIX_BYTES + 1,
            },
        ] {
            assert!(PrefixCache::<u8>::new(invalid).is_err());
        }
    }

    #[test]
    fn keys_separate_model_identity_format_and_tokens() {
        let mut cache = PrefixCache::new(PrefixCacheLimits::default()).unwrap();
        let base = key("a");
        assert!(cache.insert(base.clone(), 1, 1));
        for changed in [
            PrefixKey {
                model_identity: "other".into(),
                ..base.clone()
            },
            PrefixKey {
                input_format: super::super::INPUT_FORMAT.into(),
                ..base.clone()
            },
            key("b"),
        ] {
            assert!(cache.get(&changed).is_none());
        }
        assert_eq!(cache.get(&base), Some(&1));
        let stats = cache.stats();
        assert_eq!((stats.hits, stats.misses), (1, 3));
    }

    #[test]
    fn eviction_is_least_recently_used_and_deterministic() {
        let run = || {
            let mut cache = PrefixCache::new(PrefixCacheLimits {
                max_entries: 3,
                max_bytes: 1000,
            })
            .unwrap();
            for name in ["a", "b", "c"] {
                assert!(cache.insert(key(name), name.to_string(), 10));
            }
            assert!(cache.get(&key("a")).is_some());
            assert!(cache.insert(key("d"), "d".into(), 10));
            let present: Vec<_> = ["a", "b", "c", "d"]
                .into_iter()
                .filter(|name| cache.contains(&key(name)))
                .collect();
            (present, cache.stats())
        };
        let (present, stats) = run();
        assert_eq!(present, ["a", "c", "d"]);
        assert_eq!((stats.evictions, stats.entries, stats.bytes), (1, 3, 30));
        assert_eq!(run(), (present, stats));
    }

    #[test]
    fn byte_cap_evicts_until_fit_and_rejects_oversized_snapshots() {
        let mut cache = PrefixCache::new(PrefixCacheLimits {
            max_entries: 8,
            max_bytes: 100,
        })
        .unwrap();
        assert!(cache.insert(key("a"), 'a', 40));
        assert!(cache.insert(key("b"), 'b', 40));
        assert!(cache.insert(key("c"), 'c', 50));
        assert!(!cache.contains(&key("a")));
        assert!(cache.contains(&key("b")) && cache.contains(&key("c")));
        assert_eq!(cache.stats().bytes, 90);
        assert!(!cache.insert(key("big"), 'x', 101));
        assert_eq!(cache.stats().rejected, 1);
        assert_eq!(cache.stats().bytes, 90);
        assert!(cache.insert(key("b"), 'B', 10));
        assert_eq!(cache.get(&key("b")), Some(&'B'));
        assert_eq!((cache.stats().bytes, cache.stats().entries), (60, 2));
        cache.clear();
        assert_eq!((cache.stats().bytes, cache.stats().entries), (0, 0));
    }

    #[test]
    fn rejected_snapshots_are_never_built_and_eviction_precedes_construction() {
        use std::{cell::Cell, rc::Rc};
        struct Tracked(Rc<Cell<usize>>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
            }
        }
        let live = Rc::new(Cell::new(0usize));
        let built = Cell::new(0usize);
        let make = |limit: usize| {
            let live = live.clone();
            let built = &built;
            move || {
                built.set(built.get() + 1);
                assert!(
                    live.get() < limit,
                    "eviction must drop entries before the build"
                );
                live.set(live.get() + 1);
                Tracked(live)
            }
        };
        let mut disabled = PrefixCache::new(PrefixCacheLimits {
            max_entries: 0,
            max_bytes: 0,
        })
        .unwrap();
        assert!(!disabled.can_admit(1));
        assert!(!disabled.insert_with(key("a"), 1, make(1)));
        let mut cache = PrefixCache::new(PrefixCacheLimits {
            max_entries: 2,
            max_bytes: 100,
        })
        .unwrap();
        assert!(!cache.can_admit(101));
        assert!(!cache.insert_with(key("big"), 101, make(2)));
        assert_eq!(built.get(), 0);
        assert_eq!((disabled.stats().rejected, cache.stats().rejected), (1, 1));
        for name in ["a", "b", "c", "d"] {
            assert!(cache.can_admit(60));
            assert!(cache.insert_with(key(name), 50, make(2)));
        }
        assert_eq!((built.get(), live.get()), (4, 2));
        assert!(cache.insert_with(key("e"), 100, make(1)));
        assert_eq!((built.get(), live.get(), cache.stats().entries), (5, 1, 1));
        assert_eq!(cache.stats().evictions, 4);
    }

    #[test]
    fn zero_entries_disable_retention() {
        let mut cache = PrefixCache::new(PrefixCacheLimits {
            max_entries: 0,
            max_bytes: 0,
        })
        .unwrap();
        assert!(!cache.insert(key("a"), (), 1));
        assert!(cache.get(&key("a")).is_none());
        assert_eq!(cache.stats().rejected, 1);
    }
}

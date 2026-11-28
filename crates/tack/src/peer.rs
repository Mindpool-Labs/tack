//! Effective-UID and Unix-socket peer credential checks.
//!
//! `std` has no stable API for either, and the crate takes no `libc` dependency, so the two
//! or three needed C calls are declared here. Unsupported platforms fail closed.

use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;

mod sys {
    extern "C" {
        pub fn geteuid() -> u32;
    }

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    extern "C" {
        pub fn getpeereid(socket: i32, euid: *mut u32, egid: *mut u32) -> i32;
    }

    #[cfg(target_os = "linux")]
    extern "C" {
        pub fn getsockopt(
            socket: i32,
            level: i32,
            name: i32,
            value: *mut std::ffi::c_void,
            length: *mut u32,
        ) -> i32;
    }
}

/// The effective UID of this process.
pub fn effective_uid() -> u32 {
    // SAFETY: `geteuid` takes no arguments, cannot fail, and touches no memory we own.
    unsafe { sys::geteuid() }
}

/// The effective UID of the process on the other end of a connected Unix stream.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
pub fn peer_uid(stream: &UnixStream) -> std::io::Result<u32> {
    let mut uid = u32::MAX;
    let mut gid = u32::MAX;
    // SAFETY: the descriptor is open for the borrow, and both out-pointers are valid `u32`s.
    let status = unsafe { sys::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) };
    if status != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(uid)
}

/// The effective UID of the process on the other end of a connected Unix stream.
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "loongarch64"
    )
))]
pub fn peer_uid(stream: &UnixStream) -> std::io::Result<u32> {
    const SOL_SOCKET: i32 = 1;
    const SO_PEERCRED: i32 = 17;
    #[repr(C)]
    struct UCred {
        pid: i32,
        uid: u32,
        gid: u32,
    }
    let mut cred = UCred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut length = std::mem::size_of::<UCred>() as u32;
    // SAFETY: the descriptor is open for the borrow; `cred` and `length` are valid for writes
    // and `length` holds the exact size of `cred`.
    let status = unsafe {
        sys::getsockopt(
            stream.as_raw_fd(),
            SOL_SOCKET,
            SO_PEERCRED,
            (&mut cred as *mut UCred).cast(),
            &mut length,
        )
    };
    if status != 0 {
        return Err(std::io::Error::last_os_error());
    }
    if length as usize != std::mem::size_of::<UCred>() {
        return Err(std::io::Error::other("short SO_PEERCRED reply"));
    }
    Ok(cred.uid)
}

/// Unsupported platform: peer credentials are unknown, so the check fails closed.
#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly",
    all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "loongarch64"
        )
    )
)))]
pub fn peer_uid(_stream: &UnixStream) -> std::io::Result<u32> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "peer credentials are not supported on this platform",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_socket_pair_reports_this_process_as_its_peer() {
        let (left, right) = UnixStream::pair().unwrap();
        assert_eq!(peer_uid(&left).unwrap(), effective_uid());
        assert_eq!(peer_uid(&right).unwrap(), effective_uid());
    }
}

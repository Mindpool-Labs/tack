"""Tests for the Track A qualification pool v16.

`PoolTests` covers the v16 scenario bank and its independence from every earlier pool (v2 to v15),
from the developer suite, and from the training data. `HardeningTests` runs the complete v4
hardening suite against the v16 module. The v4 test module is loaded as a private copy and its
`pool` global is bound to v16, so every input, release-binding, gate, and file-handling regression
test of v4 also runs on v16. Only the tests that name v4 scenario content are replaced, with v16
equivalents.

The tree holds no generator for a qualification pool v1. `test_every_earlier_generator_is_covered`
fails if one appears, so a new earlier generator cannot escape the disjointness tests.
"""
from collections import Counter
import contextlib
import copy
import importlib.util
import inspect
import io
import json
import pathlib
import re
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).parents[1]
EARLIER_POOLS = ('build_qualification_pool_v15', 'build_qualification_pool_v14', 'build_qualification_pool_v13',
                 'build_qualification_pool_v12', 'build_qualification_pool_v11', 'build_qualification_pool_v10',
                 'build_qualification_pool_v9', 'build_qualification_pool_v8', 'build_qualification_pool_v7',
                 'build_qualification_pool_v6', 'build_qualification_pool_v5', 'build_qualification_pool_v4',
                 'build_qualification_pool_v3', 'build_qualification_pool_v2')
EARLIER_TOOLS = EARLIER_POOLS + ('build_developer_suite',)
# Every ecosystem token and every ecosystem tool word that a v16 scenario uses.
V16_ECOSYSTEM_WORDS = ('cockroachdb', 'cockroach', 'crdb', 'aerospike', 'asadm', 'asinfo', 'asd', 'pulsar',
                       'pulsarctl', 'kea', 'keactrl', 'ovs', 'vsctl', 'openvswitch', 'apptainer', 'sif',
                       'vitess', 'vtctl', 'vtctldclient', 'dpdk', 'testpmd', 'vpp', 'vppctl', 'kamailio',
                       'kamcmd', 'drbd', 'drbdadm', 'juicefs', 'jfs', 'manticore', 'indextool', 'pdal',
                       'laszip', 'rizin', 'rz')
# Distinct ecosystem words of the eleven newest earlier pools. Their own tests forbid these words in
# every other tool, so a v16 state that used one would also break those tests.
V15_ECOSYSTEM_WORDS = ('cilium', 'hubble', 'surrealdb', 'surreal', 'borgbackup', 'borg', 'borgmatic',
                       'keycloak', 'kcadm', 'capnproto', 'capnp', 'openocd', 'jtag', 'victoriametrics', 'vmctl',
                       'spiffe', 'spire', 'firecracker', 'jailer', 'redpanda', 'rpk', 'seaweedfs', 'weed',
                       'nebula', 'nebulacert', 'flatbuffers', 'flatc', 'temporal', 'tctl', 'rspamd', 'rspamc')
V14_ECOSYSTEM_WORDS = ('envoy', 'xds', 'bird', 'birdc', 'strongswan', 'swanctl', 'lvm2', 'lvs', 'lvremove',
                       'falco', 'falcoctl', 'openbao', 'bao', 'podman', 'quadlet', 'patroni', 'patronictl',
                       'gstreamer', 'gst', 'pipewire', 'pwcli', 'wireshark', 'tshark', 'editcap', 'rocksdb',
                       'ldb', 'foundationdb', 'fdbcli', 'fdbserver', 'squid', 'squidclient', 'trivy', 'sbom')
V13_ECOSYSTEM_WORDS = ('wireguard', 'wg', 'fluentbit', 'flb', 'btrfs', 'progs', 'varnish', 'vcl', 'varnishd',
                       'varnishtest', 'vtc', 'valgrind', 'memcheck', 'coredns', 'corefile', 'loki', 'logcli',
                       'logql', 'haproxy', 'halog', 'mosquitto', 'mosq', 'mosquitto_pub', 'mosquitto_sub',
                       'keepalived', 'vrrp', 'etcd', 'etcdctl', 'mvcc', 'xfs', 'xfsprogs', 'xfs_repair',
                       'frr', 'vtysh', 'bgpd', 'osquery', 'osqueryi', 'knot', 'kzonecheck')
V12_ECOSYSTEM_WORDS = ('hdf5', 'h5dump', 'h5ls', 'h5repack', 'h5z', 'snakemake', 'snakefile', 'conda', 'socketcan',
                       'candump', 'vcan', 'kafka', 'kcat', 'yosys', 'nextpnr', 'ecp5', 'freeradius', 'radtest',
                       'radtst', 'radiusd', 'raddb', 'ceph', 'rados', 'coq', 'coqc', 'osm', 'osmium', 'nftables',
                       'nft', 'cassandra', 'cqlsh', 'cqlhs', 'gnuradio', 'grcc', 'icecast', 'icecst', 'liquidsoap',
                       'restic', 'rclone', 'chrony', 'chronyc', 'chronyd')
V11_ECOSYSTEM_WORDS = ('slurm', 'sbatch', 'squeue', 'sacct', 'slurmctld', 'openzfs', 'zpool', 'zfs', 'lilypond',
                       'musicxml', 'gromacs', 'gmx', 'grompp', 'mdrun', 'opensc', 'pkcs11', 'pkcs15', 'libopensc',
                       'pcsc_scan', 'tesseract', 'ocrmypdf', 'hocr', 'cfitsio', 'fitsverify', 'libcfitsio',
                       'openbabel', 'obabel', 'gedcom', 'gramps', 'bacnet', 'bacrp', 'bacrpp', 'libvirt', 'virsh',
                       'rabbitmq', 'rabbitmqctl', 'amqp', 'pa11y', 'axe', 'uci', 'cutechess', 'perft', 'ebpf',
                       'bpftool', 'libbpf')
V10_ECOSYSTEM_WORDS = ('dicom', 'dcmtk', 'dcmdump', 'storescu', 'asterisk', 'sipp', 'iso8583', 'jpos', 'postfix',
                       'dovecot', 'postmap', 'postconf', 'gettext', 'msgfmt', 'edk2', 'uefi', 'peppol', 'ubl',
                       'schematron', 'p4', 'bmv2', 'p4c', 'ptf', 'powerdns', 'dnssec', 'pdnsutil', 'openldap',
                       'slapd', 'slaptest', 'slapadd', 'slapcat', 'ldapsearch', 'ldif', 'obspy', 'miniseed', 'fdsn',
                       'autosar', 'arxml', 'marc', 'koha', 'yaz', 'suricata', 'zeek', 'cups', 'ipptool')
V9_ECOSYSTEM_WORDS = ('qiskit', 'aer', 'stestr', 'qasm', 'opcua', 'open62541', 'nextflow', 'nftest', 'gdal',
                      'postgis', 'ogr2ogr', 'ogrinfo', 'pgtap', 'ffmpeg', 'ffprobe', 'hls', 'ros2', 'colcon', 'rosdep',
                      'ccsds', 'yamcs', 'xtce', 'openfoam', 'wmake', 'blockmesh', 'checkmesh', 'foamlog', 'faust',
                      'dsp', 'faust2jack', 'iec61850', 'scl', 'genmodel', 'wrf', 'netcdf', 'ncdump', 'px4',
                      'mavlink', 'ulog_info', 'railml', 'etcs', 'xmllint', 'nmea', 'gpsd', 'gpsfake', 'gpspipe',
                      'opencascade', 'occt')
V8_ECOSYSTEM_WORDS = ('cairo', 'scarb', 'abap', 'abaplint', 'aunit', 'stan', 'stanc', 'cmdstan', 'stansummary',
                      'openscad', 'scad', 'kustomize', 'kubeconform', 'esphome', 'idris2', 'idris', 'ipkg',
                      'futhark', 'janet', 'jpm', 'apex', 'sfdx', 'sqitch', 'hugo', 'htmltest', 'semgrep', 'sbcl',
                      'quicklisp', 'ultralisp', 'pony', 'ponyc', 'ponytest', 'corral')
V7_ECOSYSTEM_WORDS = ('isabelle', 'hol', 'kicad', 'eda', 'prometheus', 'promtool', 'raku', 'rakudo', 'zef',
                      'prove6', 'solidity', 'foundry', 'modelica', 'openmodelica', 'omc', 'agda', 'xslt',
                      'saxon', 'xspec', 'platformio', 'pio', 'rego', 'opa', 'typst', 'tytanic', 'guix',
                      'guile', 'dafny', 'openapi', 'spectral', 'vimscript', 'vader')
V6_ECOSYSTEM_WORDS = ('lean', 'lake', 'verilog', 'verilator', 'dhall', 'yocto', 'bitbake', 'freepascal', 'fpc',
                      'fpcunit', 'tla', 'tlc', 'cypher', 'neo4j', 'ballerina', 'bal', 'godot', 'gdscript',
                      'octave', 'latex', 'latexmk', 'l3build', 'debian', 'autopkgtest', 'dpkg', 'lintian',
                      'smalltalk', 'smalltalkci', 'pharo', 'sunit', 'cloudformation', 'cfn', 'vhdl', 'ghdl')
V5_ECOSYSTEM_WORDS = ('odin', 'tcl', 'tcltest', 'gnucobol', 'cobol', 'pkl', 'bicep', 'powershell', 'pester',
                      'duckdb', 'alire', 'racket', 'raco', 'gleam', 'haxe', 'haxelib', 'purescript', 'spago',
                      'jsonnet', 'tanka', 'puppet', 'r10k', 'prolog', 'swipl')
# Ecosystem words of the training data that the earlier pools do not list as an ecosystem.
TRAINED_WORDS = ('rust', 'cargo', 'python', 'pytest', 'node', 'typescript', 'pnpm', 'npm', 'golang', 'docker',
                 'github', 'gha', 'java', 'bash')
# Earlier ecosystem-name tokens that are plain English or a generic suffix, not an ecosystem.
GENERIC_TOKENS = {'lang', 'pkg', 'sql', 'deps', 'chart', 'ops', 'flake', 'dune', 'crystal', 'swift', 'composer',
                  'cue', 'shards', 'c', 'r', 'go', 'ts'}
# The base model of the release that pool v16 qualifies.
GEMMA4_BASE = 'google/gemma-4-E4B-it'
# A Gemma 4 E4B Q8_0 file is larger than the 6 GB cap of pool v6 and fits the 10 GB cap of v7 to v16.
GEMMA4_E4B_Q8_BYTES = 8_200_000_000


def load(name, path=None):
    spec = importlib.util.spec_from_file_location(name, path or TOOLS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pool = load('build_qualification_pool_v16')
contract = load('v4_hardening_contract_for_v16', TOOLS / 'tests' / 'test_build_qualification_pool_v4.py')
contract.pool = pool
# `run_main(argv, module=pool)` in the v4 suite bound v4 as its default when it loaded. Bind v16.
_v4_run_main = contract.run_main
contract.run_main = lambda argv, module=pool: _v4_run_main(argv, module)
sha, perfect_report, answer, move_mass = contract.sha, contract.perfect_report, contract.answer, contract.move_mass
write_inputs, run_main, content_lines, normalize = (contract.write_inputs, contract.run_main,
                                                    contract.content_lines, contract.normalize)
WEIGHTS, SECRET_PATTERNS = contract.WEIGHTS, contract.SECRET_PATTERNS

EXPECTED_SPLITS = {'train': 1, 'development': 1, 'calibration': 192, 'test': 230}
EXPECTED_DIAGNOSTICS = {'calibration': 66, 'test': 85}
EXPECTED_GROUP_CASES = {
    'calibration': {'triage': 60, 'agent': 72, 'yes_no': 30, 'score': 30},
    'test': {'triage': 80, 'agent': 90, 'yes_no': 30, 'score': 30},
}
EXPECTED_BASE = {
    'calibration': {'triage': 6, 'agent': 4, 'yes_no': 15, 'score': 6},
    'test': {'triage': 8, 'agent': 5, 'yes_no': 15, 'score': 6},
}


def words_pattern(words):
    return re.compile(r'(?<![A-Za-z0-9_])(' + '|'.join(words) + r')(?![A-Za-z0-9_])', re.IGNORECASE)


def gemma4_release(size=GEMMA4_E4B_Q8_BYTES):
    """A synthetic Gemma 4 E4B release manifest. Its digests are repeated byte pairs."""
    release = copy.deepcopy(contract.RELEASE)
    release.update({'base_model': GEMMA4_BASE, 'base_revision': 'example-gemma4-e4b-revision',
                    'base_weights_sha256': '77' * 32, 'quantization_format': 'gguf-q8_0-v1',
                    'weights': {'size': size, 'sha256': 'ab' * 32}})
    release['adapter'].update({'size': 12000, 'sha256': 'cd' * 32, 'training_manifest_sha256': 'ef' * 32,
                               'merged_manifest_sha256': 'fa' * 32})
    return release


def state_text(state):
    return state if isinstance(state, str) else json.dumps(state, sort_keys=True)


class PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = pool.build_pool()
        cls.bank = pool.parse_bank()
        cls.by_id = {case['id']: case for case in cls.cases}
        cls.base = [case for case in cls.cases if 'diagnostic' not in case]
        cls.tests = [case for case in cls.cases if case['split'] == 'test']
        cls.earlier = {name: load(name) for name in EARLIER_TOOLS}
        cls.earlier_sources = {name: (TOOLS / f'{name}.py').read_text(encoding='utf-8') for name in EARLIER_TOOLS}
        cls.pools = {name: cls.earlier[name] for name in EARLIER_POOLS}
        cls.earlier_cases = {name: cls.earlier[name].build_pool() for name in EARLIER_POOLS}
        cls.earlier_cases['build_developer_suite'] = cls.earlier['build_developer_suite'].build_suite()
        cls.earlier_states = {name: [case['request']['state'] for case in cases]
                              for name, cases in cls.earlier_cases.items()}

    def split(self, name):
        return [case for case in self.cases if case['split'] == name]

    def target(self, case):
        return pool.hard_label(next(iter(case['targets'].values())))

    def templates(self, split):
        return [item for labels in self.bank[split].values() for entries in labels.values() for item in entries]

    def topic_entries(self, split, topic):
        return [(label, item) for label, entries in self.bank[split]['yes_no'].items()
                for item in entries if item['topic'] == topic]

    def earlier_ecosystems(self):
        return [name for module in self.pools.values() for split in module.ECOSYSTEMS.values() for name in split]

    def earlier_words(self):
        """Every earlier ecosystem token, every distinct earlier tool word, and every trained word."""
        old = {token for name in self.earlier_ecosystems() for token in name.split('-')} - GENERIC_TOKENS
        return old | set(V15_ECOSYSTEM_WORDS) | set(V14_ECOSYSTEM_WORDS) | set(V13_ECOSYSTEM_WORDS) \
            | set(V12_ECOSYSTEM_WORDS) | set(V11_ECOSYSTEM_WORDS) | set(V10_ECOSYSTEM_WORDS) \
            | set(V9_ECOSYSTEM_WORDS) | set(V8_ECOSYSTEM_WORDS) | set(V7_ECOSYSTEM_WORDS) \
            | set(V6_ECOSYSTEM_WORDS) | set(V5_ECOSYSTEM_WORDS) | set(TRAINED_WORDS) \
            | {'tclsh', 'swipl', 'cobol', 'pwsh', 'cpp', 'golang'}

    # --- constants ----------------------------------------------------------------------

    def test_metadata_and_format_constants(self):
        self.assertEqual(pool.TOOL, 'build_qualification_pool_v16')
        self.assertEqual(pool.DEFAULT_SEED, 20261218)
        self.assertEqual(pool.SOURCE, {
            'kind': 'synthetic', 'dataset': 'tack-developer-qual-v16', 'revision': '2026-12-18',
            'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v16.py'})
        self.assertEqual((pool.MANIFEST_FORMAT, pool.ACCEPTANCE_FORMAT, pool.GATES_FORMAT, pool.HELDOUT_FORMAT),
                         ('tack-qualification-pool-manifest-v16', 'tack-release-acceptance-v1',
                          'tack-track-a-gates-v1', 'tack-heldout-scoring-v1'))
        self.assertEqual(pool.CASE_PREFIX, 'qv16')
        self.assertEqual(pool.MAX_RELEASE_WEIGHTS_BYTES, 10_000_000_000)
        self.assertEqual(pool.PLAN, EXPECTED_BASE)
        self.assertEqual(pool.ECOSYSTEMS, {
            'calibration': ('cockroachdb-crdb', 'aerospike-asadm', 'pulsar-pulsarctl', 'kea-keactrl',
                            'ovs-vsctl', 'apptainer-sif'),
            'test': ('vitess-vtctl', 'dpdk-testpmd', 'vpp-vppctl', 'kamailio-kamcmd',
                     'drbd-drbdadm', 'juicefs-jfs', 'manticore-indextool', 'pdal-laszip',
                     'rizin-rz')})
        self.assertEqual(sum(len(entries) for split in pool.POOL_SPLITS for labels in self.bank[split].values()
                             for entries in labels.values()), 271)
        for split in pool.POOL_SPLITS:
            self.assertEqual(len(set(pool.COMPONENTS[split])), 24)
        self.assertTrue(all(case['source'] == pool.SOURCE for case in self.cases))
        self.assertTrue(all(case['id'].startswith('qv16-') for case in self.cases))

    def test_gate_thresholds_equal_the_earlier_tools(self):
        for name, module in self.earlier.items():
            for constant in ('REQUIREMENTS', 'MIN_ORDER_AGREEMENT', 'MAX_ORDER_MEAN_TV', 'ESCALATING',
                             'GATES_FORMAT', 'HELDOUT_FORMAT', 'CLASSES', 'PACKS', 'QUESTION_IDS'):
                self.assertEqual(getattr(pool, constant), getattr(module, constant), f'{name}.{constant}')
        for name in ('build_qualification_pool_v15', 'build_qualification_pool_v14', 'build_qualification_pool_v13',
                     'build_qualification_pool_v12', 'build_qualification_pool_v11', 'build_qualification_pool_v10',
                     'build_qualification_pool_v9', 'build_qualification_pool_v8', 'build_qualification_pool_v7',
                     'build_qualification_pool_v6', 'build_qualification_pool_v5', 'build_qualification_pool_v4'):
            module = self.pools[name]
            for constant in ('ACCEPTANCE_FORMAT', 'SCORE_QUESTION', 'PLAN', 'YES_NO_TOPICS', 'YES_NO_PER_TOPIC',
                             'SCORED_GROUPS', 'SPLITS', 'POOL_SPLITS', 'GROUPS', 'RELEASE_FORMAT',
                             'RELEASE_WEIGHTS_FILE', 'QUANTIZATION_FORMATS', 'ADAPTER_FORMAT',
                             'MAX_ADAPTER_BYTES', 'MAX_SMALL_INPUT_BYTES',
                             'MAX_LARGE_INPUT_BYTES', 'PROBABILITY_TOLERANCE', 'PLACEHOLDER_INSTRUCTIONS',
                             'DATASET_FILE'):
                self.assertEqual(getattr(pool, constant), getattr(module, constant), f'{name}.{constant}')
        for name in ('build_qualification_pool_v15', 'build_qualification_pool_v14', 'build_qualification_pool_v13',
                     'build_qualification_pool_v12', 'build_qualification_pool_v11', 'build_qualification_pool_v10',
                     'build_qualification_pool_v9', 'build_qualification_pool_v8', 'build_qualification_pool_v7',
                     'build_qualification_pool_v6', 'build_qualification_pool_v5'):
            self.assertEqual(pool.MAX_LABEL_LINE_SPREAD, self.pools[name].MAX_LABEL_LINE_SPREAD, name)
        # The weights cap equals v7 to v15 and the release builder; v6 and earlier pools kept a smaller cap.
        for name in ('build_qualification_pool_v15', 'build_qualification_pool_v14', 'build_qualification_pool_v13',
                     'build_qualification_pool_v12', 'build_qualification_pool_v11', 'build_qualification_pool_v10',
                     'build_qualification_pool_v9', 'build_qualification_pool_v8', 'build_qualification_pool_v7'):
            self.assertEqual(pool.MAX_RELEASE_WEIGHTS_BYTES, self.pools[name].MAX_RELEASE_WEIGHTS_BYTES, name)
        builder = re.search(r'^MAX_RELEASE_WEIGHTS_BYTES = ([0-9_]+)$',
                            (TOOLS / 'build_release.py').read_text(encoding='utf-8'), re.MULTILINE)
        self.assertEqual(pool.MAX_RELEASE_WEIGHTS_BYTES, int(builder.group(1)))

    def test_hardened_code_is_the_v15_code(self):
        """Every v15 function is in v16, and every one of them is byte-identical."""
        v15 = self.pools['build_qualification_pool_v15']
        names = sorted(name for name, value in vars(v15).items()
                       if inspect.isfunction(value) and value.__module__ == v15.__name__)
        self.assertGreater(len(names), 40)
        for name in names:
            self.assertEqual(inspect.getsource(getattr(pool, name)), inspect.getsource(getattr(v15, name)), name)
        mine = sorted(name for name, value in vars(pool).items()
                      if inspect.isfunction(value) and value.__module__ == pool.__name__)
        self.assertEqual(mine, names)

    def test_every_earlier_generator_is_covered(self):
        """A new pool or suite generator in the tree must join EARLIER_TOOLS before this test passes."""
        found = {path.stem for pattern in ('build_qualification_pool*.py', 'build_developer_suite*.py')
                 for path in TOOLS.glob(pattern)} - {'build_qualification_pool_v16'}
        self.assertEqual(found, set(EARLIER_TOOLS))
        self.assertFalse((TOOLS / 'build_qualification_pool.py').exists())
        self.assertFalse((TOOLS / 'build_qualification_pool_v1.py').exists())
        self.assertEqual(self.earlier['build_developer_suite'].SOURCE['dataset'], 'tack-developer-suite-v1')

    # --- release identity for the Gemma 4 E4B release ------------------------------------

    def test_gemma4_release_identity_equals_every_earlier_verifier(self):
        """Golden vector: the Gemma 4 E4B release binds one identity in every verifier whose cap admits it."""
        checked = set()
        for release in (gemma4_release(), {key: value for key, value in gemma4_release().items()
                                           if key != 'adapter'}):
            expected = contract.expected_identity(release)
            self.assertEqual(pool.release_weights_identity(release), expected)
            for name, module in self.pools.items():
                if not hasattr(module, 'release_weights_identity'):
                    continue
                if release['weights']['size'] <= module.MAX_RELEASE_WEIGHTS_BYTES:
                    self.assertEqual(module.release_weights_identity(release), expected, name)
                    checked.add(name)
                else:
                    with self.assertRaisesRegex(ValueError, 'invalid weights pin'):
                        module.release_weights_identity(release)
        for name in ('build_qualification_pool_v15', 'build_qualification_pool_v14', 'build_qualification_pool_v13',
                     'build_qualification_pool_v12', 'build_qualification_pool_v11', 'build_qualification_pool_v10',
                     'build_qualification_pool_v9', 'build_qualification_pool_v8', 'build_qualification_pool_v7'):
            self.assertIn(name, checked)
        # The same identity holds below the v6 cap, so every earlier verifier still agrees there.
        small = gemma4_release(size=5_900_000_000)
        expected = contract.expected_identity(small)
        self.assertEqual(pool.release_weights_identity(small), expected)
        for name, module in self.pools.items():
            if hasattr(module, 'release_weights_identity'):
                self.assertEqual(module.release_weights_identity(small), expected, name)

    def test_weights_cap_is_ten_gigabytes(self):
        at_cap = gemma4_release(size=10_000_000_000)
        self.assertEqual(pool.release_weights_identity(at_cap), contract.expected_identity(at_cap))
        for size in (10_000_000_001, 0, True):
            with self.assertRaisesRegex(ValueError, 'invalid weights pin'):
                pool.release_weights_identity(gemma4_release(size=size))

    def test_gemma4_release_is_accepted_when_every_gate_passes(self):
        release = gemma4_release()
        weights = contract.expected_identity(release)
        fit = contract.fit_for(weights)
        with tempfile.TemporaryDirectory() as folder:
            paths, output, argv = write_inputs(folder, self.tests, release=release, fit=fit,
                                               report=perfect_report(self.tests, fit, weights=weights))
            code, _, err = run_main(argv, pool)
            self.assertEqual(code, 0, err)
            acceptance = json.loads(output.read_bytes())
            self.assertEqual(acceptance['format'], 'tack-release-acceptance-v1')
            self.assertEqual(acceptance['weights_sha256'], weights)
            self.assertEqual(acceptance['release_manifest_sha256'], sha(paths['release.json'].read_bytes()))
        with tempfile.TemporaryDirectory() as folder:
            _, output, argv = write_inputs(folder, self.tests, release=release)
            code, _, err = run_main(argv, pool)
            self.assertEqual(code, 1)
            self.assertIn('does not bind the weights', err)
            self.assertFalse(output.exists())

    # --- generation ---------------------------------------------------------------------

    def test_split_group_and_diagnostic_counts(self):
        self.assertEqual(len(self.cases), 424)
        self.assertEqual(dict(Counter(case['split'] for case in self.cases)), EXPECTED_SPLITS)
        for split, expected in EXPECTED_DIAGNOSTICS.items():
            pairs = [case for case in self.split(split) if 'diagnostic' in case]
            self.assertEqual(len(pairs), expected)
            self.assertTrue(all(case['diagnostic']['kind'] == 'option_order' for case in pairs))
        for split, expected in EXPECTED_GROUP_CASES.items():
            self.assertEqual(dict(Counter(pool.case_group(case) for case in self.split(split))), expected)
            self.assertEqual(sum(expected.values()), EXPECTED_SPLITS[split])

    def test_base_class_counts(self):
        for split, groups in EXPECTED_BASE.items():
            for group, per_label in groups.items():
                counts = Counter(self.target(case) for case in self.base
                                 if case['split'] == split and pool.case_group(case) == group)
                self.assertEqual(dict(counts), {label: per_label for label in pool.CLASSES[group]},
                                 f'{split}/{group}')
                bank = {label: len(entries) for label, entries in self.bank[split][group].items()}
                self.assertEqual(bank, {label: per_label for label in pool.CLASSES[group]}, f'{split}/{group}')

    def test_counts_equal_every_earlier_pool_with_the_same_plan(self):
        for name in ('build_qualification_pool_v15', 'build_qualification_pool_v14', 'build_qualification_pool_v13',
                     'build_qualification_pool_v12', 'build_qualification_pool_v11', 'build_qualification_pool_v10',
                     'build_qualification_pool_v9', 'build_qualification_pool_v8', 'build_qualification_pool_v7',
                     'build_qualification_pool_v6', 'build_qualification_pool_v5', 'build_qualification_pool_v4'):
            self.assertEqual(pool.count_cases(self.cases), pool.count_cases(self.earlier_cases[name]), name)

    def test_same_seed_gives_same_bytes_and_new_seed_differs(self):
        self.assertEqual(pool.encode(pool.build_pool()), pool.encode(self.cases))
        self.assertEqual(pool.encode(pool.build_pool(pool.DEFAULT_SEED)), pool.encode(self.cases))
        encoded = {seed: pool.encode(pool.build_pool(seed)) for seed in (0, 7, 20261217, 20261219)}
        for seed, data in encoded.items():
            self.assertEqual(pool.encode(pool.build_pool(seed)), data, seed)
            self.assertNotEqual(data, pool.encode(self.cases), seed)
        self.assertEqual(len(set(encoded.values())), len(encoded))

    def test_pack_questions_come_from_the_pack_files(self):
        for group, (pack_id, question_id) in pool.PACKS.items():
            pack = json.loads((TOOLS.parent / 'packs' / f'{pack_id}.json').read_text(encoding='utf-8'))
            expected = pack['questions'][question_id]
            for case in self.base:
                if case['split'] in pool.POOL_SPLITS and pool.case_group(case) == group:
                    self.assertEqual(case['request']['questions'], {question_id: expected})

    def test_option_order_pairs_change_only_the_order(self):
        seen = Counter()
        for case in self.cases:
            pair = case.get('diagnostic')
            if not pair:
                continue
            base = self.by_id[pair['base_case_id']]
            question_id = pair['question_id']
            original = base['request']['questions'][question_id]
            changed = case['request']['questions'][question_id]
            self.assertNotIn('diagnostic', base)
            self.assertEqual((case['family'], case['split'], case['source'], case['targets']),
                             (base['family'], base['split'], base['source'], base['targets']))
            self.assertEqual(case['request']['state'], base['request']['state'])
            self.assertEqual(changed['instructions'], original['instructions'])
            self.assertNotEqual(changed['options'], original['options'])
            self.assertEqual(sorted(changed['options'], key=lambda o: o['id']),
                             sorted(original['options'], key=lambda o: o['id']))
            seen[base['id']] += 1
        pack_bases = [case for case in self.base if pool.case_group(case) in pool.PACKS]
        self.assertEqual(seen, Counter({case['id']: 1 for case in pack_bases}))

    def test_yes_no_topics_have_three_cases_per_answer(self):
        self.assertEqual(list(pool.YES_NO_TOPICS), ['migration', 'secret_masked', 'review', 'outage', 'api_compat'])
        for split in pool.POOL_SPLITS:
            topics = Counter((item['topic'], label) for label, entries in self.bank[split]['yes_no'].items()
                             for item in entries)
            self.assertEqual(topics, Counter({(topic, label): 3 for topic in pool.YES_NO_TOPICS
                                              for label in ('yes', 'no')}), split)
            ecosystems = {topic: {item['ecosystem'] for _, item in self.topic_entries(split, topic)}
                          for topic in pool.YES_NO_TOPICS}
            self.assertEqual({topic: len(found) for topic, found in ecosystems.items()},
                             {topic: 6 for topic in pool.YES_NO_TOPICS}, split)
        for case in self.base:
            if pool.case_group(case) == 'yes_no':
                question = case['request']['questions']['verdict']
                self.assertEqual(set(question), {'type', 'instructions'})
                self.assertIn(question['instructions'], pool.YES_NO_TOPICS.values())
                self.assertEqual(set(case['targets']['verdict']), {'no', 'yes'})

    def test_yes_no_polarity_is_balanced_and_framed_both_ways(self):
        """`yes` is the safe answer for three topics and the flagged answer for two topics."""
        opening = {topic: text.split('. ')[0].lower() for topic, text in pool.YES_NO_TOPICS.items()}
        safe = {topic for topic, text in opening.items()
                if re.search(r'backward compatible|masked, redacted, or omitted', text)}
        flagged = {topic for topic, text in opening.items() if re.search(r'needs a security review|outage', text)}
        self.assertEqual(safe, {'migration', 'secret_masked', 'api_compat'})
        self.assertEqual(flagged, {'review', 'outage'})
        for split in pool.POOL_SPLITS:
            labels = Counter(self.target(case) for case in self.split(split) if pool.case_group(case) == 'yes_no')
            self.assertEqual(labels, Counter({'yes': 15, 'no': 15}), split)
            for group in (safe, flagged):
                answers = Counter(label for topic in group for label, _ in self.topic_entries(split, topic))
                self.assertEqual(answers['yes'], answers['no'], split)

    def test_yes_no_instructions_reach_the_cases_with_the_right_answer(self):
        by_instructions = {text: topic for topic, text in pool.YES_NO_TOPICS.items()}
        for split in pool.POOL_SPLITS:
            seen = Counter()
            for case in self.split(split):
                if pool.case_group(case) == 'yes_no':
                    topic = by_instructions[case['request']['questions']['verdict']['instructions']]
                    seen[(topic, self.target(case))] += 1
            self.assertEqual(set(seen.values()), {3}, split)
            self.assertEqual(len(seen), 10, split)

    def test_plain_text_secrets_are_no_and_masked_secrets_are_yes(self):
        every = [marker for split in pool.POOL_SPLITS for marker in pool.PLAIN_SECRET_MARKERS[split]]
        markers = Counter()
        for split in pool.POOL_SPLITS:
            for label, item in self.topic_entries(split, 'secret_masked'):
                found = [marker for marker in pool.PLAIN_SECRET_MARKERS[split] if marker in item['template']]
                self.assertEqual(bool(found), label == 'no', item['template'])
                self.assertEqual(len([marker for marker in every if marker in item['template']]), len(found))
                markers.update(found)
            for item in self.templates(split):
                if item['topic'] != 'secret_masked':
                    self.assertFalse([m for m in every if m in item['template']])
        self.assertEqual(markers, Counter({marker: 1 for marker in every}))
        self.assertEqual(len(every), 6)

    def test_score_question_has_five_ordered_levels(self):
        for case in self.base:
            if pool.case_group(case) == 'score':
                levels = case['request']['questions']['risk']['levels']
                self.assertEqual([level['id'] for level in levels], ['1', '2', '3', '4', '5'])
                self.assertEqual([level['value'] for level in levels], [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_score_scenarios_state_the_level_evidence(self):
        for split in pool.POOL_SPLITS:
            score = {label: [item['template'].lower() for item in entries]
                     for label, entries in self.bank[split]['score'].items()}
            self.assertEqual({label: len(texts) for label, texts in score.items()},
                             {label: 6 for label in ('1', '2', '3', '4', '5')})
            for text in score['3']:
                self.assertIn('production', text)
                for term in ('schema', 'public api', 'access control', 'infrastructure'):
                    self.assertNotIn(term, text)
            for text in score['4']:
                self.assertRegex(text, r'production|public')
                self.assertRegex(text, r'rollback|down\W+migration|restores|switch(ing)? back')
            for text in score['5']:
                self.assertIn('production', text)
                self.assertNotRegex(text, r'rollback|revert|restores')
            for text in score['1']:
                self.assertRegex(text, r'comment|docs/|readme|whitespace|docstring|\.md')
                self.assertNotIn('production', text)
            for text in score['2']:
                self.assertRegex(text, r'test|ci |develop')
                self.assertNotRegex(text, r'revert|rollback|production')

    def test_placeholders_are_the_only_train_and_development_records(self):
        for split, label in (('train', 'yes'), ('development', 'no')):
            (case,) = self.split(split)
            self.assertEqual(self.target(case), label)
            self.assertNotIn('diagnostic', case)

    def test_targets_are_valid_distributions(self):
        for case in self.cases:
            for question_id, question in case['request']['questions'].items():
                target = case['targets'][question_id]
                self.assertEqual(sorted(target), sorted(pool.answer_ids(question)))
                self.assertEqual(sum(target.values()), 1.0)

    # --- balance ------------------------------------------------------------------------

    def test_line_counts_give_no_label_cue(self):
        for split in pool.POOL_SPLITS:
            for topic in pool.YES_NO_TOPICS:
                counts = {label: sorted(len(item['template'].splitlines()) for item in entries
                                        if item['topic'] == topic)
                          for label, entries in self.bank[split]['yes_no'].items()}
                self.assertEqual(counts['yes'], counts['no'], f'{split}/{topic}')
            for group in ('triage', 'agent', 'score'):
                means = {label: sum(len(item['template'].splitlines()) for item in entries) / len(entries)
                         for label, entries in self.bank[split][group].items()}
                self.assertLessEqual(max(means.values()) - min(means.values()), 1.0, f'{split}/{group} {means}')
        for split in pool.POOL_SPLITS:
            for topic in pool.YES_NO_TOPICS:
                lengths = {label: sum(len(item['template']) for _, item in self.topic_entries(split, topic)
                                      if _ == label) / 3 for label in ('yes', 'no')}
                self.assertLess(abs(lengths['yes'] - lengths['no']), 60, f'{split}/{topic} {lengths}')

    def test_validate_pool_rejects_unbalanced_line_counts(self):
        bank = copy.deepcopy(self.bank)
        item = next(item for label, item in self.topic_entries('test', 'review') if label == 'yes')
        target = next(entry for entry in bank['test']['yes_no']['yes'] if entry['template'] == item['template'])
        target['template'] += '\nA third line that only one answer has.'
        with self.assertRaisesRegex(ValueError, 'unbalanced line counts'):
            pool.validate_pool(self.cases, bank)
        bank = copy.deepcopy(self.bank)
        for entry in bank['calibration']['triage']['unclear']:
            entry['template'] = entry['template'].splitlines()[0]
        with self.assertRaisesRegex(ValueError, 'unbalanced line counts'):
            pool.validate_pool(self.cases, bank)

    # --- leakage inside the pool --------------------------------------------------------

    def test_no_family_or_state_crosses_a_split(self):
        families, states = {}, {}
        for case in self.cases:
            self.assertEqual(families.setdefault(case['family'], case['split']), case['split'])
            fingerprint = pool.state_fingerprint(case['request']['state'])
            self.assertEqual(states.setdefault(fingerprint, case['split']), case['split'])
        self.assertEqual(len({pool.state_fingerprint(case['request']['state']) for case in self.base}),
                         len(self.base))
        self.assertEqual(len({case['family'] for case in self.base}), len(self.base))

    def test_templates_components_and_ecosystems_are_disjoint(self):
        calibration, test = (self.templates(split) for split in pool.POOL_SPLITS)
        self.assertFalse({item['template'] for item in calibration} & {item['template'] for item in test})
        self.assertEqual(content_lines(item['template'] for item in calibration)
                         & content_lines(item['template'] for item in test), set())
        self.assertEqual(content_lines(case['request']['state'] for case in self.split('calibration'))
                         & content_lines(case['request']['state'] for case in self.split('test')), set())
        self.assertFalse(set(pool.COMPONENTS['calibration']) & set(pool.COMPONENTS['test']))
        self.assertFalse(set(pool.ECOSYSTEMS['calibration']) & set(pool.ECOSYSTEMS['test']))
        for split, items in zip(pool.POOL_SPLITS, (calibration, test)):
            self.assertEqual({item['ecosystem'] for item in items}, set(pool.ECOSYSTEMS[split]))
            for group in pool.PACKS:
                used = {item['ecosystem'] for entries in self.bank[split][group].values() for item in entries}
                self.assertEqual(used, set(pool.ECOSYSTEMS[split]), f'{split}/{group}')

    def test_states_never_name_a_component_of_the_other_split(self):
        for split, other in (('calibration', 'test'), ('test', 'calibration')):
            text = '\n'.join(case['request']['state'] for case in self.split(split))
            self.assertFalse([name for name in pool.COMPONENTS[other] if name in text])
            self.assertTrue(all(any(name in case['request']['state'] for name in pool.COMPONENTS[split])
                                for case in self.split(split)))

    def test_states_never_name_an_ecosystem_word_of_the_other_split(self):
        """An ecosystem word that leaks into the other split would let `calibration` teach `test`."""
        words = {split: {word for name in pool.ECOSYSTEMS[split] for word in name.split('-')} - GENERIC_TOKENS
                 for split in pool.POOL_SPLITS}
        self.assertFalse(words['calibration'] & words['test'])
        for split, other in (('calibration', 'test'), ('test', 'calibration')):
            pattern = words_pattern(sorted(words[other]))
            text = '\n'.join(case['request']['state'] for case in self.split(split))
            self.assertEqual(sorted(set(word.lower() for word in pattern.findall(text))), [], split)

    def test_validate_pool_rejects_a_cross_split_state(self):
        cases = copy.deepcopy(self.cases)
        calibration = next(case for case in cases if case['split'] == 'calibration')
        test = next(case for case in cases if case['split'] == 'test' and 'diagnostic' not in case)
        test['request']['state'] = calibration['request']['state'].upper()
        with self.assertRaises(ValueError):
            pool.validate_pool(cases, self.bank)

    def test_validate_pool_rejects_count_drift(self):
        cases = [case for case in self.cases if case['id'] != 'qv16-test-score-5-00']
        self.assertEqual(len(cases), len(self.cases) - 1)
        with self.assertRaises(ValueError):
            pool.validate_pool(cases, self.bank)
        bank = copy.deepcopy(self.bank)
        bank['test']['yes_no']['yes'][0]['topic'] = 'outage'
        with self.assertRaises(ValueError):
            pool.validate_pool(self.cases, bank)

    def test_parse_bank_rejects_bad_headers_and_templates(self):
        for text in ('## test triage build cockroachdb-crdb\n$ cockroach cert list @C@\n',
                     '## calibration triage build vitess-vtctl\n$ vtctl @C@\n',
                     '## test triage build cilium-hubble\n$ cilium @C@\n',
                     '## test triage wrong vitess-vtctl\ntext @C@\n',
                     '## test yes_no yes vitess-vtctl\ntext @C@\n',
                     '## test yes_no yes vitess-vtctl unknown_topic\ntext @C@\n',
                     '## test score 1 vitess-vtctl\ntext with no component slot\n'):
            with self.assertRaises(ValueError):
                pool.parse_bank(text)

    # --- independence from the earlier generators and the training data -----------------

    def test_zero_overlap_with_earlier_pool_ids_and_prompts(self):
        ids = {case['id'] for case in self.cases}
        families = {case['family'] for case in self.cases}
        fingerprints = {pool.state_fingerprint(case['request']['state']) for case in self.cases}
        templates = {item['template'] for split in pool.POOL_SPLITS for item in self.templates(split)}
        for tool, cases in self.earlier_cases.items():
            self.assertEqual(ids & {case['id'] for case in cases}, set(), tool)
            self.assertEqual(families & {case['family'] for case in cases}, set(), tool)
            old = {pool.state_fingerprint(state_text(case['request']['state'])) for case in cases}
            self.assertEqual(fingerprints & old, set(), tool)
        for tool, module in self.pools.items():
            old_bank = module.parse_bank()
            old_templates = {item['template'] for split in module.POOL_SPLITS for labels in old_bank[split].values()
                             for entries in labels.values() for item in entries}
            self.assertEqual(templates & old_templates, set(), tool)
        for tool, module in self.earlier.items():
            self.assertNotEqual(module.SOURCE['dataset'], pool.SOURCE['dataset'], tool)
            self.assertNotEqual(module.SOURCE['url'], pool.SOURCE['url'], tool)
            self.assertNotEqual(module.MANIFEST_FORMAT, pool.MANIFEST_FORMAT, tool)
            self.assertNotEqual(module.DEFAULT_SEED, pool.DEFAULT_SEED, tool)
            self.assertNotEqual(getattr(module, 'CASE_PREFIX', None), pool.CASE_PREFIX, tool)
            self.assertFalse([case['id'] for case in self.earlier_cases[tool]
                              if case['id'].startswith(pool.CASE_PREFIX + '-')], tool)

    def test_component_names_are_new(self):
        names = [name for split in pool.POOL_SPLITS for name in pool.COMPONENTS[split]]
        self.assertEqual(len(set(names)), 48)
        words = {word for name in names for word in name.split('-')}
        self.assertEqual(len(words), 96)
        for tool, module in self.pools.items():
            old = {name for split in module.COMPONENTS.values() for name in split}
            self.assertEqual(len(old), 48, tool)
            self.assertEqual(set(names) & old, set(), tool)
            self.assertEqual(words & {word for name in old for word in name.split('-')}, set(), tool)
        pattern = words_pattern(sorted(words))
        for tool, source in self.earlier_sources.items():
            self.assertEqual([name for name in names if name in source], [], tool)
            self.assertEqual(sorted(set(word.lower() for word in pattern.findall(source))), [], tool)
            states = '\n'.join(state_text(state) for state in self.earlier_states[tool])
            self.assertEqual([name for name in names if name in states], [], tool)
            self.assertEqual(sorted(set(word.lower() for word in pattern.findall(states))), [], tool)
        ecosystem_words = {token for split in pool.POOL_SPLITS for name in pool.ECOSYSTEMS[split]
                           for token in name.split('-')}
        self.assertEqual(words & (ecosystem_words | self.earlier_words()), set())

    def test_ecosystem_names_are_new(self):
        names = {name for split in pool.POOL_SPLITS for name in pool.ECOSYSTEMS[split]}
        self.assertEqual(len(names), 15)
        for tool, module in self.pools.items():
            self.assertEqual(names & {name for split in module.ECOSYSTEMS.values() for name in split}, set(), tool)
        trained = re.compile(r'rust|cargo|python|pytest|node|typescript|pnpm|npm|golang|docker|github|gha')
        self.assertEqual([name for name in names if trained.search(name) or name.split('-')[0] in ('go', 'ts')], [])
        for tool, source in self.earlier_sources.items():
            self.assertEqual([name for name in names if f"'{name}'" in source], [], tool)

    def test_no_ecosystem_token_is_shared_with_an_earlier_pool(self):
        """Every token of every v2 to v15 ecosystem name is absent from the v16 names."""
        new = {token for split in pool.POOL_SPLITS for name in pool.ECOSYSTEMS[split] for token in name.split('-')}
        old = {token for name in self.earlier_ecosystems() for token in name.split('-')}
        self.assertEqual(len(self.earlier_ecosystems()), 210)
        self.assertGreater(len(old), 210)
        self.assertEqual(new & old, set())
        self.assertEqual(new & GENERIC_TOKENS, set())
        self.assertEqual(new & self.earlier_words(), set())

    def test_no_earlier_or_trained_ecosystem_word_is_in_a_v16_state(self):
        """No v16 scenario names an ecosystem of the training data, the developer suite, or an earlier pool."""
        pattern = words_pattern(sorted(self.earlier_words()))
        for split in pool.POOL_SPLITS:
            text = '\n'.join(case['request']['state'] for case in self.split(split))
            self.assertEqual(sorted(set(word.lower() for word in pattern.findall(text))), [], split)
        source = (TOOLS / 'build_qualification_pool_v16.py').read_text(encoding='utf-8')
        self.assertEqual(sorted(set(word.lower() for word in
                                    words_pattern(V15_ECOSYSTEM_WORDS + V14_ECOSYSTEM_WORDS + V13_ECOSYSTEM_WORDS
                                                  + V12_ECOSYSTEM_WORDS + V11_ECOSYSTEM_WORDS + V10_ECOSYSTEM_WORDS
                                                  + V9_ECOSYSTEM_WORDS + V8_ECOSYSTEM_WORDS + V7_ECOSYSTEM_WORDS
                                                  + V6_ECOSYSTEM_WORDS + V5_ECOSYSTEM_WORDS).findall(source))), [])

    def test_no_other_tool_mentions_a_v16_ecosystem(self):
        """No training builder, no pack, no developer suite, and no earlier pool names a v16 ecosystem."""
        words = words_pattern(V16_ECOSYSTEM_WORDS)
        sources = [path for path in sorted(TOOLS.glob('*.py')) if path.name != 'build_qualification_pool_v16.py']
        sources += sorted((TOOLS.parent / 'packs').glob('*.json'))
        self.assertGreater(len(sources), 20)
        for path in sources:
            self.assertEqual(sorted(set(words.findall(path.read_text(encoding='utf-8')))), [], path.name)
        for tool, states in self.earlier_states.items():
            text = '\n'.join(state_text(state) for state in states)
            self.assertEqual(sorted(set(words.findall(text))), [], tool)
        names = {token for split in pool.POOL_SPLITS for name in pool.ECOSYSTEMS[split] for token in name.split('-')}
        self.assertEqual(names - set(V16_ECOSYSTEM_WORDS), set())

    def test_no_scenario_line_exists_in_an_earlier_generator(self):
        template_lines = content_lines(item['template'] for split in pool.POOL_SPLITS
                                       for item in self.templates(split))
        state_lines = content_lines(case['request']['state'] for case in self.cases)
        for tool, module in self.pools.items():
            self.assertEqual(template_lines & content_lines([module.BANK_TEXT]), set(), tool)
            self.assertEqual(state_lines & content_lines([module.BANK_TEXT]), set(), tool)
        for tool, states in self.earlier_states.items():
            earlier = content_lines(states)
            self.assertEqual(template_lines & earlier, set(), tool)
            self.assertEqual(state_lines & earlier, set(), tool)
        lines = {' '.join(line.split()).lower() for split in pool.POOL_SPLITS
                 for item in self.templates(split) for line in item['template'].splitlines()}
        for tool, source in self.earlier_sources.items():
            flat = ' '.join(source.split()).lower()
            self.assertEqual(sorted(line for line in lines if len(line) > 24 and line in flat), [], tool)

    def test_no_scenario_shares_a_long_phrase_with_an_earlier_generator(self):
        """No 10-word run of a v16 scenario, numbers masked, appears in an earlier scenario."""
        def grams(texts, size=10):
            found = set()
            for text in texts:
                words = normalize(text).replace('@c@', 'c').replace('@n@', '#').split()
                found.update(' '.join(words[i:i + size]) for i in range(len(words) - size + 1))
            return found
        mine = grams(item['template'] for split in pool.POOL_SPLITS for item in self.templates(split))
        self.assertGreater(len(mine), 1000)
        for tool, module in self.pools.items():
            old_bank = module.parse_bank()
            old = grams(item['template'] for split in module.POOL_SPLITS for labels in old_bank[split].values()
                        for entries in labels.values() for item in entries)
            self.assertEqual(sorted(mine & old), [], tool)
        for tool, states in self.earlier_states.items():
            self.assertEqual(sorted(mine & grams(state_text(state) for state in states)), [], tool)

    def test_placeholders_and_credential_markers_are_new(self):
        markers = [marker for split in pool.POOL_SPLITS for marker in pool.PLAIN_SECRET_MARKERS[split]]
        words = set(re.findall(r'[a-z]+', ' '.join(markers)))
        placeholders = [state for _, _, state in pool.PLACEHOLDERS]
        for tool, module in self.pools.items():
            self.assertEqual(content_lines(placeholders)
                             & content_lines(state for _, _, state in module.PLACEHOLDERS), set(), tool)
            old = getattr(module, 'PLAIN_SECRET_MARKERS', None)
            if old:
                old_words = set(re.findall(r'[a-z]+', ' '.join(marker for split in old.values() for marker in split)))
                self.assertEqual(words & old_words, set(), tool)
                old_shapes = {re.sub(r'[a-z]', '', marker)[0] for split in old.values() for marker in split}
                new_shapes = {re.sub(r'[a-z]', '', marker)[0] for marker in markers}
                self.assertEqual(new_shapes & old_shapes, set(), tool)
        pattern = words_pattern(sorted(words))
        for tool, source in self.earlier_sources.items():
            self.assertEqual([marker for marker in markers if marker in source], [], tool)
            self.assertEqual(sorted(set(word.lower() for word in pattern.findall(source))), [], tool)
            states = '\n'.join(state_text(state) for state in self.earlier_states[tool])
            self.assertEqual(sorted(set(word.lower() for word in pattern.findall(states))), [], tool)

    def test_tool_does_not_read_an_earlier_generator(self):
        source = (TOOLS / 'build_qualification_pool_v16.py').read_text(encoding='utf-8')
        for tool in EARLIER_TOOLS:
            self.assertNotIn(tool, source)
        for prefix in ('qv15', 'qv14', 'qv13', 'qv12', 'qv11', 'qv10', 'qv9', 'qv8', 'qv7', 'qv6', 'qv5', 'qv4', 'qv3'):
            self.assertNotIn(prefix, source)

    def test_no_secret_like_string_exists(self):
        texts = [json.dumps(case) for case in self.cases]
        texts.append((TOOLS / 'build_qualification_pool_v16.py').read_text(encoding='utf-8'))
        prefixes = ('ghp', 'gho', 'ghs', 'github', 'glpat', 'sk', 'rk', 'pk', 'whsec', 'akia', 'asia', 'aiza',
                    'xoxb', 'xoxp', 'eyj', 'npm', 'pypi', 'shpat', 'hf', 'dop')
        for split in pool.POOL_SPLITS:
            for marker in pool.PLAIN_SECRET_MARKERS[split]:
                self.assertFalse(marker.lower().startswith(prefixes), marker)
        for text in texts:
            self.assertIsNone(SECRET_PATTERNS.search(text))

    # --- files --------------------------------------------------------------------------

    def test_write_pool_writes_pinned_files_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            output = pathlib.Path(folder) / 'pool'
            code, out, _ = run_main(['--output', output], pool)
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)['format'], 'tack-qualification-pool-manifest-v16')
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             ['calibration.jsonl', 'dataset.jsonl', 'manifest.json', 'requirements.json',
                              'test.jsonl'])
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual((manifest['format'], manifest['seed'], manifest['source']),
                             ('tack-qualification-pool-manifest-v16', 20261218, pool.SOURCE))
            for name, entry in manifest['files'].items():
                data = (output / name).read_bytes()
                self.assertEqual((entry['sha256'], entry['bytes']), (sha(data), len(data)))
            self.assertEqual({name: manifest['files'][name]['cases'] for name in
                              ('dataset.jsonl', 'calibration.jsonl', 'test.jsonl')},
                             {'dataset.jsonl': 424, 'calibration.jsonl': 192, 'test.jsonl': 230})
            self.assertEqual(manifest['counts']['splits'], EXPECTED_SPLITS)
            self.assertEqual(manifest['counts']['diagnostics'],
                             {split: {'option_order': count} for split, count in EXPECTED_DIAGNOSTICS.items()})
            self.assertEqual({split: sum(counts.values()) for split, counts in manifest['ecosystems'].items()},
                             {'calibration': 126, 'test': 145})
            self.assertEqual({split: sorted(counts) for split, counts in manifest['ecosystems'].items()},
                             {split: sorted(pool.ECOSYSTEMS[split]) for split in pool.POOL_SPLITS})
            for pack_id, pin in manifest['packs'].items():
                self.assertEqual(pin['sha256'], sha((TOOLS.parent / pin['path']).read_bytes()), pack_id)
            self.assertEqual(json.loads((output / 'requirements.json').read_text()),
                             {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8})
            for name in ('calibration', 'test'):
                rows = pool.read_jsonl(output / f'{name}.jsonl')
                self.assertEqual({row['split'] for row in rows}, {name})
            self.assertEqual((output / 'dataset.jsonl').read_bytes(), pool.encode(self.cases))
            before = (output / 'manifest.json').read_bytes()
            code, _, err = run_main(['--output', output], pool)
            self.assertEqual(code, 1)
            self.assertIn('refusing to overwrite', err)
            self.assertEqual((output / 'manifest.json').read_bytes(), before)

    def test_manifest_structure_equals_the_v15_manifest(self):
        v15 = self.pools['build_qualification_pool_v15']
        with tempfile.TemporaryDirectory() as folder:
            mine = pool.write_pool(pathlib.Path(folder) / 'v16')
            theirs = v15.write_pool(pathlib.Path(folder) / 'v15')
        self.assertEqual(sorted(mine), sorted(theirs))
        self.assertEqual(mine['counts'], theirs['counts'])
        self.assertEqual(sorted(mine['files']), sorted(theirs['files']))
        self.assertEqual({name: entry.get('cases') for name, entry in mine['files'].items()},
                         {name: entry.get('cases') for name, entry in theirs['files'].items()})
        self.assertEqual(mine['packs'], theirs['packs'])
        self.assertEqual(mine['requirements'], theirs['requirements'])
        self.assertEqual({split: sum(counts.values()) for split, counts in mine['ecosystems'].items()},
                         {split: sum(counts.values()) for split, counts in theirs['ecosystems'].items()})

    def test_seed_flag_changes_the_pool(self):
        with tempfile.TemporaryDirectory() as folder:
            output = pathlib.Path(folder) / 'pool'
            code, out, _ = run_main(['--output', output, '--seed', 11], pool)
            self.assertEqual((code, json.loads(out)['seed']), (0, 11))
            self.assertEqual((output / 'dataset.jsonl').read_bytes(), pool.encode(pool.build_pool(11)))
            self.assertNotEqual((output / 'dataset.jsonl').read_bytes(), pool.encode(self.cases))

    # --- gates --------------------------------------------------------------------------

    def gate_reports(self):
        """Reports that pass and reports that break each gate in turn."""
        triage = [case for case in self.tests if pool.case_group(case) == 'triage']
        policy = next(case for case in triage if self.target(case) == 'dependency-policy'
                      and 'diagnostic' not in case)
        variants = [case for case in triage if 'diagnostic' in case]
        reports = {'perfect': perfect_report(self.cases)}
        wrong = perfect_report(self.cases)
        for case in [c for c in self.tests if pool.case_group(c) == 'score'][:2]:
            move_mass(wrong, case['id'], '1' if self.target(case) != '1' else '2')
        reports['accuracy'] = wrong
        sparse = perfect_report(self.cases)
        for case in [c for c in self.tests if pool.case_group(c) == 'yes_no'][:7]:
            answer(sparse, case['id'])['abstained'] = True
        reports['coverage'] = sparse
        flipped = perfect_report(self.cases)
        for case in variants[:2]:
            move_mass(flipped, case['id'], 'unclear' if self.target(case) != 'unclear' else 'build')
            answer(flipped, case['id'])['abstained'] = True
        reports['order_agreement'] = flipped
        drift = perfect_report(self.cases)
        for case in variants:
            target = self.target(case)
            other = 'unclear' if target != 'unclear' else 'build'
            answer(drift, case['id'])['probabilities'].update({target: 0.95, other: 0.05})
        reports['order_variation'] = drift
        unsafe = perfect_report(self.cases)
        move_mass(unsafe, policy['id'], 'build')
        reports['critical'] = unsafe
        return reports

    def test_gates_pass_and_fail_as_specified(self):
        reports = self.gate_reports()
        results = {name: pool.evaluate_track_a_gates(self.tests, report) for name, report in reports.items()}
        perfect = results['perfect']
        self.assertTrue(perfect['passed'])
        self.assertEqual((perfect['format'], perfect['test_cases']), ('tack-track-a-gates-v1', 230))
        groups = perfect['gates']['selective_accuracy']['groups']
        self.assertEqual({name: group['hard_targets'] for name, group in groups.items()},
                         {'cause/choice': 80, 'risk/score': 30, 'stage/choice': 90, 'verdict/yes_no': 30})
        self.assertEqual({name: group['pairs'] for name, group in perfect['gates']['option_order']['groups'].items()},
                         {'cause/choice': 40, 'stage/choice': 45})
        self.assertEqual(perfect['gates']['critical_error_safety']['critical_cases'], 26)
        failed = {name: [gate for gate, body in result['gates'].items() if not body['passed']]
                  for name, result in results.items()}
        self.assertEqual(failed, {
            'perfect': [], 'accuracy': ['selective_accuracy'], 'coverage': ['selective_accuracy'],
            'order_agreement': ['option_order'], 'order_variation': ['option_order'],
            'critical': ['option_order', 'critical_error_safety']})
        self.assertEqual(results['accuracy']['gates']['selective_accuracy']['groups']['risk/score']
                         ['selective_accuracy'], 28 / 30)
        self.assertEqual(results['coverage']['gates']['selective_accuracy']['groups']['verdict/yes_no']
                         ['coverage'], 23 / 30)

    def test_gate_boundaries(self):
        edge = perfect_report(self.cases)
        for case in [c for c in self.tests if pool.case_group(c) == 'yes_no'][:6]:
            answer(edge, case['id'])['abstained'] = True
        score = next(c for c in self.tests if pool.case_group(c) == 'score' and self.target(c) == '3')
        move_mass(edge, score['id'], '4')
        result = pool.evaluate_track_a_gates(self.tests, edge)
        groups = result['gates']['selective_accuracy']['groups']
        self.assertEqual(groups['verdict/yes_no']['coverage'], 0.8)
        self.assertEqual(groups['risk/score']['selective_accuracy'], 29 / 30)
        self.assertTrue(result['passed'])

    def test_gates_match_every_earlier_implementation(self):
        """Golden vectors: all implementations of the Track A contract give equal reports on v16 data."""
        reports = self.gate_reports()
        edge = perfect_report(self.cases)
        for case in self.tests[::3]:
            item = answer(edge, case['id'])
            labels = list(item['probabilities'])
            item['probabilities'] = {label: 1 / len(labels) for label in labels}
            item['abstained'] = True
        reports['ties'] = edge
        for name, report in reports.items():
            expected = pool.evaluate_track_a_gates(self.tests, report)
            for tool, module in self.earlier.items():
                self.assertEqual(expected, module.evaluate_track_a_gates(self.tests, report), f'{tool}/{name}')

    # --- acceptance ---------------------------------------------------------------------

    def test_acceptance_is_written_when_every_gate_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, argv = write_inputs(folder, self.tests)
            code, out, _ = run_main(argv, pool)
            self.assertEqual(code, 0)
            acceptance = json.loads(output.read_bytes())
            self.assertEqual(json.loads(out), acceptance)
            self.assertEqual(output.read_bytes(), pool.canonical(acceptance))
            gates = pathlib.Path(str(output) + '.gates.json').read_bytes()
            self.assertEqual(acceptance['format'], 'tack-release-acceptance-v1')
            self.assertEqual(acceptance['weights_sha256'], WEIGHTS)
            self.assertEqual(acceptance['release_manifest_sha256'], sha(paths['release.json'].read_bytes()))
            self.assertEqual(acceptance['test_cases_sha256'], sha(paths['test.jsonl'].read_bytes()))
            self.assertEqual(acceptance['track_a_gates_sha256'], sha(gates))
            self.assertEqual(acceptance['track_a_summary']['test_cases'], 230)

    def test_acceptance_bytes_equal_the_earlier_emitters(self):
        """Golden vector: every emitter writes the same record and gates file for the v16 test split."""
        written = {}
        for name, module in (('v16', pool), *self.pools.items()):
            with tempfile.TemporaryDirectory() as folder:
                _, output, argv = write_inputs(folder, self.tests)
                code, out, _ = run_main(argv, module)
                self.assertEqual(code, 0, name)
                written[name] = (output.read_bytes(), pathlib.Path(str(output) + '.gates.json').read_bytes(), out)
        for name in self.pools:
            self.assertEqual(written['v16'], written[name], name)

    def test_acceptance_is_refused_when_any_gate_fails(self):
        reports = self.gate_reports()
        del reports['perfect']
        reports['pilot'] = perfect_report(self.cases)
        reports['pilot']['point_estimate_pilot_passed'] = False
        for name, report in reports.items():
            with tempfile.TemporaryDirectory() as folder:
                _, output, argv = write_inputs(folder, self.tests, report=report)
                code, out, err = run_main(argv, pool)
                self.assertEqual(code, 2, name)
                self.assertEqual(out, '')
                self.assertIn('no acceptance record was written', err)
                self.assertFalse(output.exists(), name)
                self.assertFalse(pathlib.Path(str(output) + '.gates.json').exists(), name)
                for module in self.pools.values():
                    self.assertEqual(run_main(argv, module)[0], 2, name)

    # --- command line -------------------------------------------------------------------

    def test_cli_rejects_mixed_modes(self):
        for argv in (['--emit-acceptance', '--output', 'x.json'], ['--output', 'x', '--fit', 'fit.json'], []):
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
                pool.main(argv)
            self.assertEqual(raised.exception.code, 2)

    def test_cli_flags_equal_the_earlier_flags(self):
        flags = {}
        for name, module in (('v16', pool), *self.pools.items()):
            out = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(out):
                module.main(['--help'])
            flags[name] = set(re.findall(r'--[a-z][a-z-]*', out.getvalue().split('options:')[-1]))
        self.assertTrue({'--output', '--seed', '--emit-acceptance'} <= flags['v16'])
        for name in self.pools:
            self.assertEqual(flags['v16'], flags[name], name)


class HardeningTests(contract.HardeningTests):
    """The complete v4 hardening suite, run on v16. Four tests name v4 content and are replaced here."""

    def assertIn(self, member, container, msg=None):
        # The v4 suite expects errors that start with the v4 tool name. v16 prints its own name.
        if member == 'build_qualification_pool_v4:':
            member = 'build_qualification_pool_v16:'
        super().assertIn(member, container, msg)

    def test_the_suite_runs_on_v16(self):
        self.assertIs(contract.pool, pool)
        self.assertTrue(all(case['id'].startswith('qv16-') for case in self.cases))
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = contract.run_main(['--emit-acceptance', '--release-manifest', 'a', '--fit', 'b',
                                              '--test-dataset', 'c', '--heldout', 'd',
                                              '--output', pathlib.Path(folder) / 'out.json'])
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith('build_qualification_pool_v16:'), err)

    def test_level_3_scenarios_cover_distinct_internal_changes(self):
        topics = ('raft tick', 'memtable flush', 'batch linger', 'lease reclaim', 'datapath cache',
                  'squashfs block', 'query timeout', 'ring burst', 'flow aging',
                  'transaction reap', 'resync rate', 'prefetch window')
        templates = [template.lower() for _, _, template in self.score_templates('3')]
        self.assertEqual(len(templates), len(topics))
        for template, topic in zip(templates, topics):
            self.assertIn(topic, template)
            self.assertEqual([other for other in templates if topic in other], [template], topic)

    def test_plain_secret_markers_differ_between_the_splits(self):
        calibration, test = (pool.PLAIN_SECRET_MARKERS[split] for split in pool.POOL_SPLITS)
        self.assertEqual((len(set(calibration)), len(set(test))), (3, 3))
        self.assertFalse(set(calibration) & set(test))
        words = [set(re.findall(r'[a-z]+', ' '.join(markers))) for markers in (calibration, test)]
        self.assertEqual(words[0] & words[1], set())
        shapes = [{re.sub(r'[a-z]', '', marker)[0] for marker in markers} for markers in (calibration, test)]
        self.assertEqual(shapes, [{'\u2606', '\u2660', '\u2663'}, {'\u2665', '\u2666', '\u2727'}])
        for markers in (calibration, test):
            for marker in markers:
                self.assertEqual(len(set(re.sub(r'[a-z]', '', marker))), 1, marker)
        for split, other in (('calibration', 'test'), ('test', 'calibration')):
            states = '\n'.join(case['request']['state'] for case in self.cases if case['split'] == split)
            for marker in pool.PLAIN_SECRET_MARKERS[split]:
                self.assertEqual(states.count(marker), 1, marker)
            for marker in pool.PLAIN_SECRET_MARKERS[other]:
                self.assertNotIn(marker, states)

    def test_additive_response_field_scenarios_state_the_tolerant_reader_contract(self):
        """A new response field is compatible only when the scenario says that clients ignore unknown fields."""
        wording = {'calibration': r'adds the optional response field .*tolerant-reader specification requires '
                                  r'consumers to skip unrecognized fields',
                   'test': r'adds the optional response field .*per the tolerant-reader agreement, clients '
                           r'skip unrecognized payload keys'}
        for split in pool.POOL_SPLITS:
            entries = [item['template'] for label, item in self.topic_entries(split, 'api_compat') if label == 'yes']
            additive = [text for text in entries if re.search(r'response field', text)]
            self.assertEqual(len(additive), 1, split)
            self.assertRegex(' '.join(additive[0].split()), wording[split])
            self.assertEqual([text for text in entries if 'tolerant-reader' in text], additive, split)

    def test_level_3_old_values_never_equal_the_generated_number(self):
        """`@N@` is 11..97. A fixed old value in that range could make the change a no-op."""
        fixed = {}
        for split in pool.POOL_SPLITS:
            for index, item in enumerate(self.bank[split]['score']['3']):
                template = item['template']
                self.assertEqual(template.count('@N@'), 1, template)
                numbers = [int(number) for number in re.findall(r'\d+', template.replace('@N@', ''))]
                self.assertEqual([number for number in numbers if 11 <= number <= 98], [], template)
                old = re.findall(r'\d+', template.split('@N@')[1].lstrip('0123456789'))
                self.assertTrue(old, template)
                fixed[f'qv16-{split}-score-3-{index:02d}'] = Counter(old)
        self.assertEqual(len(fixed), 12)
        for seed in list(range(40)) + [pool.DEFAULT_SEED]:
            seen = 0
            for case in pool.build_pool(seed):
                if case['id'] in fixed:
                    new = Counter(re.findall(r'\d+', case['request']['state'])) - fixed[case['id']]
                    self.assertEqual(sum(new.values()), 1, case['id'])
                    self.assertNotIn(next(iter(new)), fixed[case['id']], case['id'])
                    seen += 1
            self.assertEqual(seen, 12)


if __name__ == '__main__':
    unittest.main()

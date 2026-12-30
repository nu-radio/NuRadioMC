#!/usr/bin/env python
"""
Files which the CI tests download from the data servers.

The setup job downloads all files listed here once and stores them in a cache which all test jobs read (see
``.github/actions/build-ci-data``). A file that is not listed still works, but every run downloads it again:
``--check`` warns about such files. The key of the cache contains a hash of this script, so changing the list
creates a new cache.
"""
import argparse
import functools
import hashlib
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# AntennaModels/<name>/<name>.pkl
ANTENNA_MODELS = [
    "LOFAR_LBA_X",
    "LOFAR_LBA_Y",
    "RNOG_hpol_v4_8inch_center_n1.74",
    "RNOG_quadslot_v3_air_rescaled_to_n1.74",
    "RNOG_vpol_4inch_center_n1.73",
    "RNOG_vpol_v1_n1.73",
    "RNOG_vpol_v3_5inch_center_n1.74",
    "XFDTD_Hpol_150mmHole_n1.78",
    "XFDTD_Vpol_CrossFeed_150mmHole_n1.78",
    "bicone_v8_InfFirn",
    "bicone_v8_inf_n1.78",
    "createLPDA_100MHz_InfAir",
    "createLPDA_100MHz_InfFirn",
    "createLPDA_100MHz_InfFirn_n1.4",
    "createLPDA_100MHz_v2_InfFirn_n1.4",
]

# file in the repository: path on the data server.
# A name ending in "/" is a folder into which the archive from the server is unpacked
FILES = {
    "NuRadioMC/utilities/data/BGR18_dsigma_dy_H2O.npz": "cross_sections/BGR18_dsigma_dy_H2O.npz",
    "NuRadioMC/SignalGen/ARZ/shower_library/library_v1.2.pkl": "shower_library/library_v1.2.pkl",
    "NuRadioReco/test/data/cr-noiseless-with-delays.nur": "github_ci/cr-noiseless-with-delays.nur",
    "NuRadioReco/test/data/station23/run325/combined.root": "rnog_share/forced_triggers/station23_run325.root",
    "NuRadioReco/examples/Interactive/data/lofar/": "lofar_share/lofar-sample-event.tar.gz",
    "NuRadioReco/examples/Interactive/data/rnog/": "rnog_share/mattak_ci/station23.tar.gz",
}
FILES.update({
    "NuRadioReco/detector/AntennaModels/{0}/{0}.pkl".format(name): "AntennaModels/{0}/{0}.pkl".format(name)
    for name in ANTENNA_MODELS})

# file in the repository: station id and time, exported from the RNO-G hardware database
DETECTOR_FILES = {
    "NuRadioReco/test/data/rnog_detector/station11_2024-02-03.json.xz": ("11", "2024-02-03"),
    "NuRadioReco/test/data/rnog_detector/station23_2022-08-04.json.xz": ("23", "2022-08-04T06:00:00"),
}

# configurations for which we download PROPOSAL tables. They have their own cache, because they depend on the version
PROPOSAL_CONFIGS = ["Greenland"]
PROPOSAL_FOLDER = "NuRadioMC/EvtGen/proposal_tables"

# What is stored in the cache. Must not match files tracked by git, because restoring the cache would overwrite them.
# GitHub only finds a cache if this list is the same (incl. the order) as when it was saved
CACHED_PATHS = [
    "NuRadioReco/examples/Interactive/data",
    "NuRadioReco/test/data",
    "NuRadioReco/detector/AntennaModels",
    "NuRadioMC/utilities/data/*.npz",
    "NuRadioMC/SignalGen/ARZ/shower_library/*.pkl",
]

# sha1 sums of the current versions, a new version needs a new cache
HASH_FILES = {
    "NuRadioReco/detector/antenna_models_hash.json": "{}",
    "NuRadioMC/SignalGen/ARZ/shower_library/shower_lib_hash.json": "library_v{}.pkl",
}


def warn(title, message):
    """ Print a warning which GitHub shows in the summary of the run """
    print("::warning title={}::{}".format(title, message), flush=True)


def print_environment():
    """ Print keys and paths of the caches in the format of $GITHUB_ENV """
    import proposal

    checksum = hashlib.sha256()
    for filename in [os.path.abspath(__file__)] + sorted(HASH_FILES):
        with open(os.path.join(ROOT, filename), "rb") as f:
            checksum.update(f.read())
    checksum = checksum.hexdigest()[:16]

    # the tables depend on the compiler, i.e., on the OS (OS_VERSION is set by setup-python-env)
    tables = "proposal-tables-{}-{}-v{}-".format(platform.system(), os.environ["OS_VERSION"], proposal.__version__)

    print("CI_DATA_PATH<<END\n{}\nEND".format("\n".join(CACHED_PATHS)))
    print("CI_DATA_KEY=ci-data-all-" + checksum)
    print("PROPOSAL_TABLES_PATH=" + PROPOSAL_FOLDER)
    print("PROPOSAL_TABLES_PREFIX=" + tables)
    print("PROPOSAL_TABLES_KEY=" + tables + checksum)


def get_unlisted_files():
    """ Return all files in the cached folders which are neither tracked by git nor listed in this script """
    files = subprocess.check_output(
        ["git", "ls-files", "--others", "-z", "--"] + CACHED_PATHS + [PROPOSAL_FOLDER], cwd=ROOT).decode()
    listed = list(FILES) + list(DETECTOR_FILES)
    folders = tuple(name for name in listed if name.endswith("/"))
    folders += tuple("{}/{}/".format(PROPOSAL_FOLDER, config) for config in PROPOSAL_CONFIGS)

    # NuRadioReco.utilities.dataservers leaves lock files behind
    return [name for name in files.split("\0")
            if name and not name.endswith(".lock") and name not in listed and not name.startswith(folders)]


def check():
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--"] + CACHED_PATHS + [PROPOSAL_FOLDER], cwd=ROOT)
    for name in tracked.decode().split("\0")[:-1]:
        warn("Tracked file in CI cache", "{} is tracked by git, please exclude it from CACHED_PATHS in "
             ".github/ci_data.py: restoring the cache overwrites it".format(name))

    for name in get_unlisted_files():
        warn("CI data not cached", "{} is downloaded in every run, please add it to .github/ci_data.py".format(name))


def remove_unlisted():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        sys.exit("--remove-unlisted deletes data files and only runs in the CI")

    for name in get_unlisted_files():
        print("Removing {}, not listed in .github/ci_data.py".format(name))
        os.remove(os.path.join(ROOT, name))


def is_available(name):
    """ Return whether a listed file (in its current version) or the content of a listed folder exists """
    path = os.path.join(ROOT, name)
    if name.endswith("/"):
        return os.path.isdir(path) and any(not entry.endswith(".lock") for entry in os.listdir(path))

    if not os.path.exists(path):
        return False

    for hash_file, pattern in HASH_FILES.items():
        with open(os.path.join(ROOT, hash_file)) as f:
            hashes = {pattern.format(key): value for key, value in json.load(f).items()}

        if os.path.basename(name) in hashes:
            sha1 = hashlib.sha1()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(2 ** 20), b""):
                    sha1.update(block)

            return sha1.hexdigest() == hashes[os.path.basename(name)]

    return True


@functools.lru_cache(maxsize=None)
def get_servers():
    """ Return the servers which respond within a few seconds, to not wait for a broken server with every file """
    from NuRadioReco.utilities.dataservers import get_available_dataservers_by_responsetime

    servers = get_available_dataservers_by_responsetime()
    print("Responding data servers: {}".format(servers), flush=True)
    return servers


def download_file(name):
    from NuRadioReco.utilities.dataservers import download_from_dataserver

    path = os.path.join(ROOT, name)
    if name.endswith("/"):
        download_from_dataserver(FILES[name], path + "sample-data.tar.gz", dataservers=get_servers())
    else:
        if os.path.exists(path):  # outdated
            os.remove(path)
        download_from_dataserver(FILES[name], path, unpack_tarball=False, dataservers=get_servers())


def export_detector(name):
    script = os.path.join(ROOT, "NuRadioReco/test/RNO_G/export_detector_file.py")
    subprocess.check_call([sys.executable, script, *DETECTOR_FILES[name], os.path.join(ROOT, name)])


def download_tables(config):
    from NuRadioMC.EvtGen.proposal_table_manager import download_proposal_tables

    download_proposal_tables(config, tables_path=os.path.join(ROOT, PROPOSAL_FOLDER, config))


def download(names, function):
    """ Call ``function`` for every name. Return whether all calls worked """
    complete = True
    for name in names:
        try:
            function(name)
        except Exception as err:  # the tests try again, so go on with the other files
            warn("CI data not available", "Could not get {} ({})".format(name, type(err).__name__))
            complete = False

    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--environment", action="store_true", help="Print keys and paths of the caches")
    group.add_argument("--download-data", action="store_true", help="Download all missing files")
    group.add_argument("--download-tables", action="store_true", help="Download the PROPOSAL tables")
    group.add_argument("--remove-unlisted", action="store_true", help="Delete cached files which are not listed")
    group.add_argument("--check", action="store_true", help="Warn about files which are not listed, or tracked by git")
    args = parser.parse_args()

    if args.environment:
        print_environment()
    elif args.check:
        check()
    elif args.remove_unlisted:
        remove_unlisted()
    elif args.download_data:
        complete = download([name for name in FILES if not is_available(name)], download_file)
        complete &= download([name for name in DETECTOR_FILES if not is_available(name)], export_detector)
        sys.exit(0 if complete else 1)
    elif args.download_tables:
        sys.exit(0 if download(PROPOSAL_CONFIGS, download_tables) else 1)

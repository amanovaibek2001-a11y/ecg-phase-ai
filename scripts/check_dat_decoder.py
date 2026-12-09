"""Check our own format-212 decoder against wfdb (step 3.6; the fallback for the wfdb 6 reading bug on record 105).

    python scripts\\check_dat_decoder.py            # data\\raw\\mitdb

For every record wfdb can read, every channel is read by wfdb and by `decode_212`; the two must be identical
(max |difference| 0). Records wfdb cannot read are listed, decoded by hand and only sanity-checked
(length, finite values, range). No test split annotations or results are looked at; only signal samples are compared.
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

from ecg_phase_ai.datasets.mitbih import decode_212


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    args = parser.parse_args()
    import wfdb

    directory = Path(args.dir)
    names = sorted(p.stem for p in directory.glob("*.hea"))
    if not names:
        print(f"error: no records in {directory}", file=sys.stderr)
        return 1
    same, worst, failed = 0, 0.0, []
    for name in names:
        path = str(directory / name)
        header = wfdb.rdheader(path)
        for ch in header.sig_name:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    ref = np.asarray(wfdb.rdrecord(path, channel_names=[ch]).p_signal[:, 0], dtype=np.float64)
            except Exception as exc:
                failed.append((name, ch, str(exc)))
                continue
            ours = decode_212(path, ch)
            diff = float(np.max(np.abs(ours - ref))) if len(ours) == len(ref) else float("inf")
            worst = max(worst, diff)
            same += diff == 0.0
            if diff != 0.0:
                print(f"DIFFERENT: record {name} channel {ch}: lengths {len(ours)} / {len(ref)}, max |diff| {diff}")
    print(f"channels identical to wfdb: {same}; worst |difference|: {worst}")
    for name, ch, msg in failed:
        header = wfdb.rdheader(str(directory / name))
        ours = decode_212(str(directory / name), ch)
        ok = len(ours) == header.sig_len and bool(np.all(np.isfinite(ours)))
        print(f"wfdb cannot read {name} {ch} ({msg[:60]}); by hand: {len(ours)} samples (header {header.sig_len}), "
              f"min {ours.min():.3f} max {ours.max():.3f} mV, {'plausible' if ok else 'PROBLEM'}")
    return 0 if worst == 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

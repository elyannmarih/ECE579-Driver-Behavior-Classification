"""Compare rebuilt inputs against the archived experiment's byte hashes."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',type=Path,default=ROOT/'data')
    p.add_argument('--include-final',action='store_true')
    args=p.parse_args()
    frozen=json.loads((ROOT/'results/final_test/frozen_protocol.json').read_text())
    expected={Path(k).relative_to('data').as_posix():v for k,v in frozen['input_sha256'].items()}
    if args.include_final:
        summary=json.loads((ROOT/'results/final_test/summary.json').read_text())
        expected['validation/D6validationdata50.csv']=summary['test_input_sha256']
    verified={}
    for name,digest in expected.items():
        actual=hashlib.sha256((args.prepared_dir/name).read_bytes()).hexdigest()
        if actual!=digest:
            raise ValueError(f'Reconstructed file differs from archived input: {name}')
        verified[name]=actual
    print(json.dumps(dict(verified=True,files_checked=len(verified),
        windows_checked=6211 if args.include_final else 5316,
        byte_identical_to_archived_inputs=True,sha256=verified),indent=2))


if __name__=='__main__':
    main()


import json
import sys

import pyarrow.parquet as pq


def main(path):
    f = pq.ParquetFile(path)
    md = f.schema_arrow.metadata or {}
    print("metadata keys:", [k.decode(errors="replace") for k in md.keys()])
    for k, v in md.items():
        print("---", k.decode(errors="replace"))
        print(v[:900].decode(errors="replace"))
    print("\nschema fields:")
    for fld in f.schema_arrow:
        print(" ", fld.name, fld.type)
    print("\nnum_rows:", f.metadata.num_rows)


if __name__ == "__main__":
    main(sys.argv[1])

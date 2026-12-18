import argparse
import re
import sys

import pandas as pd
import polars as pl


def get_params(argv):
    parser = argparse.ArgumentParser(description='Annotation file creation and edition.')
    subparsers = parser.add_subparsers(title='subcommands', help='To get help for a subcommand type: subcommand --help')

    fix_annotations = subparsers.add_parser('fix_annotations', help='Fix annotation file')

    fix_annotations.add_argument('--init', metavar='STR', help='Initial annotation file name', type=str, required=True)
    fix_annotations.add_argument('--correction', metavar='STR', help='Correction file name', type=str, required=True)
    fix_annotations.add_argument('--out', metavar='STR', help='Output file name', type=str, required=True)
    fix_annotations.set_defaults(func=fix_annotation_file)

    add_fov_idx = subparsers.add_parser('add_fov', help='Add a FOV indices to the annotation file')
    add_fov_idx.add_argument('--init', metavar='STR', help='Initial annotation file name', type=str, required=True)
    add_fov_idx.add_argument('--out', metavar='STR', help='Output file name', type=str, required=True)
    add_fov_idx.set_defaults(func=add_fov_indices)

    a = parser.parse_args()
    return a


def add_fov_indices(a: argparse.Namespace):
    initial_filename, out_filename = a.init, a.out
    initial_annotations = pl.read_csv(initial_filename)
    df = initial_annotations.select(
        pl.col('filename'),
        pl.col('deltaz'),
        pl.col('filename').str.extract(r'((\d+-)?Pos\d+(_\d+)?)', 1).rank("dense").sub(1).alias("fov")
    )
    df.write_csv(out_filename, separator=',')

def fix_annotation_file(a: argparse.Namespace):
    initial_filename, correction_filename, out_filename = a.init, a.correction, a.out
    initial_annotations = pd.read_csv(initial_filename, sep=',', header=0)
    corrections = pd.read_csv(correction_filename, sep=',', header=0)
    corrected_annotations = initial_annotations.copy(deep=True)

    epsilon = 1e-10

    for row in initial_annotations.itertuples():
        for correction in corrections.itertuples():
            if re.search('/'+correction.FOV+'/', row.filename) is not None:
                new_deltaz = float(f'{row.deltaz + 0.2 * (correction.z_layer - 30):.2}')
                if abs(new_deltaz) < epsilon:
                    new_deltaz = 0.0
                # print(str(row.filename) + ': ' + f'{initial_annotations.iloc[row.Index]["deltaz"]} =>{new_deltaz}')
                corrected_annotations.loc[row.Index] = (row.filename, new_deltaz)

    print(corrected_annotations)
    corrected_annotations.to_csv(out_filename, sep=',', index=False)

if __name__ == '__main__':
    a = get_params(sys.argv[1:])
    a.func(a)

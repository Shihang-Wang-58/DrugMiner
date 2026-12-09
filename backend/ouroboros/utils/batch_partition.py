import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib

# Use headless backend for plotting
matplotlib.use('Agg')

ROOT = os.path.dirname(__file__)
sys.path.append(os.path.join(ROOT, '..'))

import advanced_partition


def find_column(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None


def process_all(base_dirs=None):
    """Process all CSVs under given base directories.

    base_dirs can be None (default -> both 'classification' and 'regression'),
    a string (single category) or an iterable of category names. Passing a
    plain string previously caused iteration over its characters (bug).
    """
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
    np.random.seed(1207)

    if base_dirs is None:
        base_dirs = ('classification', 'regression')
    elif isinstance(base_dirs, str):
        base_dirs = [base_dirs]

    for category in base_dirs:
        category_dir = os.path.join(ROOT, category)
        if not os.path.isdir(category_dir):
            logging.warning(f"Category directory not found: {category_dir}")
            continue

        for dirpath, dirnames, filenames in os.walk(category_dir):
            for fname in filenames:
                if not fname.lower().endswith('.csv'):
                    continue
                file_path = os.path.join(dirpath, fname)
                dataset_name = os.path.splitext(fname)[0]
                source_folder = os.path.relpath(dirpath, ROOT)
                logging.info(f"Processing {category} -> {file_path} (source: {source_folder})")
                try:
                    df = pd.read_csv(file_path)
                except Exception as e:
                    logging.error(f"Failed to read CSV {file_path}: {e}")
                    continue

                smiles_col = find_column(df.columns, advanced_partition.smiles_column_names)
                label_col = find_column(df.columns, advanced_partition.label_column_names)
                if smiles_col is None or label_col is None:
                    logging.error(f"Could not find SMILES/Label columns in {file_path}. Skipping.")
                    logging.error(f"Columns available: {list(df.columns)}")
                    continue

                df2 = df[[smiles_col, label_col]].copy()
                df2.columns = ['SMILES', 'Label']

                out_dir = os.path.join(ROOT, 'partitioned', category, dataset_name)
                os.makedirs(out_dir, exist_ok=True)

                try:
                    advanced_partition.process(
                        df2,
                        smiles_column='SMILES',
                        label_column='Label',
                        output_path=out_dir,
                        dataset_name=dataset_name
                    )
                except Exception as e:
                    logging.exception(f"Error processing {file_path}: {e}")


if __name__ == '__main__':
    process_all()

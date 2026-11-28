# =========================================================================
# Memory-optimized MMCTRDataLoader for Google Colab
# =========================================================================

import gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate


class ParquetDataset(Dataset):
    def __init__(self, data_path, chunk_size=250_000):
        self.column_index = dict()
        self.darray = self.load_data(data_path, chunk_size=chunk_size)

    def __getitem__(self, index):
        return self.darray[index, :]

    def __len__(self):
        return self.darray.shape[0]

    def load_data(self, data_path, chunk_size=250_000):
        pf = pq.ParquetFile(data_path)
        total_rows = pf.metadata.num_rows
        schema_names = pf.schema_arrow.names

        # Lire un premier petit batch pour déterminer la largeur de chaque colonne
        first_batch = next(pf.iter_batches(batch_size=min(1024, max(1, total_rows)))).to_pandas()
        col_widths = {}
        total_cols = 0
        for col in schema_names:
            s = first_batch[col]
            if s.dtype == "object" or hasattr(s.iloc[0], "__len__") and not isinstance(s.iloc[0], (str, bytes)):
                width = len(s.iloc[0])
                self.column_index[col] = [total_cols + i for i in range(width)]
                col_widths[col] = width
                total_cols += width
            else:
                self.column_index[col] = total_cols
                col_widths[col] = 1
                total_cols += 1
        del first_batch
        gc.collect()

        # Allouer directement le tableau final en float32 pour réduire l'empreinte RAM
        out = np.zeros((total_rows, total_cols), dtype=np.float32)
        row_offset = 0

        for batch in pf.iter_batches(batch_size=chunk_size):
            df = batch.to_pandas()
            n = len(df)
            for col in schema_names:
                width = col_widths[col]
                idx = self.column_index[col]
                if width == 1:
                    out[row_offset:row_offset + n, idx] = df[col].to_numpy(dtype=np.float32, na_value=0.0)
                else:
                    arr = np.vstack(df[col].to_numpy()).astype(np.float32, copy=False)
                    out[row_offset:row_offset + n, idx] = arr
                    del arr
            row_offset += n
            del df, batch
            gc.collect()

        return out[:row_offset]


class MMCTRDataLoader(DataLoader):
    def __init__(self, feature_map, data_path, item_info, batch_size=32, shuffle=False,
                 num_workers=0, max_len=100, **kwargs):
        if not data_path.endswith(".parquet"):
            data_path += ".parquet"
        self.dataset = ParquetDataset(data_path)
        column_index = self.dataset.column_index
        super().__init__(
            dataset=self.dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=BatchCollator(feature_map, max_len, column_index, item_info),
        )
        self.num_samples = len(self.dataset)
        self.num_blocks = 1
        self.num_batches = int(np.ceil(self.num_samples / self.batch_size))

    def __len__(self):
        return self.num_batches


class BatchCollator(object):
    def __init__(self, feature_map, max_len, column_index, item_info):
        self.feature_map = feature_map
        self.max_len = max_len
        self.column_index = column_index

        # Pré-extraire les colonnes utiles de item_info en tableaux numpy compacts
        all_cols = set(list(self.feature_map.features.keys()) + self.feature_map.labels)
        info_df = pd.read_parquet(item_info)
        self.item_arrays = {}
        for col in info_df.columns:
            if col in all_cols:
                s = info_df[col]
                if s.dtype == "object" or (len(s) > 0 and hasattr(s.iloc[0], "__len__") and not isinstance(s.iloc[0], (str, bytes))):
                    arr = np.vstack(s.to_numpy())
                    if np.issubdtype(arr.dtype, np.floating):
                        self.item_arrays[col] = arr.astype(np.float32, copy=False)
                    else:
                        self.item_arrays[col] = arr.astype(np.int64, copy=False)
                else:
                    if np.issubdtype(s.dtype, np.floating):
                        self.item_arrays[col] = s.to_numpy(dtype=np.float32, na_value=0.0)
                    else:
                        self.item_arrays[col] = s.to_numpy(dtype=np.int64)
        del info_df
        gc.collect()

    def __call__(self, batch):
        batch_tensor = default_collate(batch)
        all_cols = set(list(self.feature_map.features.keys()) + self.feature_map.labels)
        batch_dict = {}
        for col, idx in self.column_index.items():
            if col in all_cols:
                batch_dict[col] = batch_tensor[:, idx]

        batch_seqs = batch_dict["hist_seq"][:, -self.max_len:].long()
        del batch_dict["hist_seq"]
        mask = (batch_seqs > 0).float()

        item_index = batch_dict["item_id"].long().numpy().reshape(-1, 1)
        del batch_dict["item_id"]

        batch_items = np.hstack([batch_seqs.numpy(), item_index]).flatten()
        item_dict = {}
        for col, arr in self.item_arrays.items():
            item_dict[col] = torch.from_numpy(arr[batch_items])

        return batch_dict, item_dict, mask

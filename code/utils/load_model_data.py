"""
Module for loading and setting up models for gradient computation.
"""
import copy
from functools import partial
import math
import os
import logging
import torch
from torch.utils.data import DataLoader
from PIL import Image
import tempfile
import json
from swift.llm.train import SwiftSft
from swift.llm import HfConfigFactory


from swift.llm import (
    load_dataset, LazyLLMDataset
)
from swift.utils import is_master, get_logger

from .cot_masking import make_last_target_encode_wrapper

logger = get_logger()


def get_chunk(rows, num_chunks, chunk_index):
    """Return one deterministic contiguous shard of a sequence."""
    if num_chunks <= 0:
        raise ValueError("num_chunks must be positive")
    chunk_size = math.ceil(len(rows) / num_chunks)
    chunks = [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]
    if not 0 <= chunk_index < len(chunks):
        raise IndexError("chunk_index is outside the available shards")
    return chunks[chunk_index]


class ChunkDataset:
    def __init__(self, args, input_file, template, use_step_masking=False):
        """
        Args:
            args: Runtime configuration.
            input_file: Input JSONL path.
            template: Model prompt template.
            use_step_masking: Whether to restrict labels to one reasoning step.
                - False: use ``template.encode`` for the full prefix.
                - True: use ``make_last_target_encode_wrapper`` for one step.
        """
        self.args = args
        self.train_dataset = input_file
        self.template = template
        self.use_step_masking = use_step_masking
        self.original_data_size = None

    def _write_temp_jsonl(self, data_list):
        """Write a list of dicts to a temp jsonl file and return its path."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.jsonl') as temp_file:
            for item in data_list:
                temp_file.write(json.dumps(item) + '\n')
            return temp_file.name

    def _load_dataset_from_list(self, data_list, **kwargs):
        """Load in-memory rows through the JSONL interface used by ms-swift.

        Args:
            data_list: Dataset rows.
            **kwargs: Arguments forwarded to ``load_dataset``.

        Returns:
            The processed ms-swift dataset.
        """
        temp_file_path = self._write_temp_jsonl(data_list)
        try:
            # Reuse the framework's file-based loader to preserve its schema handling.
            return load_dataset(temp_file_path, **kwargs)
        finally:
            # Always remove the intermediate file.
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
    
    # Mirrors the dataset preparation stage in ms-swift SFT.
    def prepare_dataset(self, args):
        num_chunks = getattr(args, 'num_chunks', 1)
        chunk_idx = getattr(args, 'chunk_idx', 0)
        dataset = self._get_dataset(num_chunks, chunk_idx)
        dataset = self._post_process_dataset(dataset)
        self._show_dataset(dataset)
        return dataset

    # Mirrors the dataset loading stage in ms-swift SFT.
    def _get_dataset(self, num_chunks=1, chunk_idx=0):
        args = self.args
        dataset = self.train_dataset
        with open(dataset, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f if line.strip()]
        self.original_data_size = len(data)

        chunk_data = get_chunk(data, num_chunks, chunk_idx)

        dataset_kwargs = args.get_dataset_kwargs()
        train_dataset, _ = self._load_dataset_from_list(
            chunk_data, split_dataset_ratio=0, shuffle=False, **dataset_kwargs)
        logger.info(f'Loaded dataset: {train_dataset}')

        return train_dataset

    # Mirrors the dataset post-processing stage in ms-swift SFT.
    def _post_process_dataset(self, train_dataset):
        """Choose full-prefix or single-step label masking before encoding."""
        args = self.args
        template = self.template
        
        if self.use_step_masking:
            # Restrict labeled tokens to the requested reasoning step.
            encode_fn = make_last_target_encode_wrapper(template)
            logger.info("Using step masking: collecting gradients for specific step only")
        else:
            # Preserve the standard full-prefix encoding.
            encode_fn = template.encode
            logger.info("Using full encoding: collecting gradients for all steps up to current")
        
        train_dataset = LazyLLMDataset(
            train_dataset, encode_fn, strict=True, random_state=args.data_seed)

        return train_dataset
    
    def _show_dataset(self, train_dataset):
        if is_master():
            inputs = train_dataset[0] if hasattr(train_dataset, '__len__') else next(iter(train_dataset))
            if isinstance(inputs, list):
                inputs = inputs[0]
            self.template.print_inputs(inputs)
        elif hasattr(train_dataset, '__len__'):
            # Avoid the random mismatch issue in LazyLLMDataset.
            inputs = train_dataset[0]

    def get_data_collator(self):
        template = self.template
        padding_to = None
        return partial(template.data_collator, padding_to=padding_to)
    
    def get_train_dataloader(self, train_dataset, data_collator, batch_size, shuffle=False, drop_last=False,
                             num_workers=4, pin_memory=True, persistent_workers=False, prefetch_factor=10):
        dataloader_params = {
            'collate_fn': data_collator,
            'num_workers': num_workers,
            'pin_memory': pin_memory,
            'persistent_workers': persistent_workers,
            'prefetch_factor': prefetch_factor
        }
        batch_sampler_params = {
            'drop_last': drop_last,
            'shuffle': shuffle,
        }

        return DataLoader(
            train_dataset,
            batch_size=batch_size,
            **batch_sampler_params,
            **dataloader_params
        )


class SwiftInstantiator(SwiftSft):
    def __init__(self, args = None):
        self.args = args
        self.args.gradient_checkpointing = True

        self._prepare_model_tokenizer()
        self._post_torch_init()
        self._prepare_template()

        self._post_init()
        
    def _post_torch_init(self):
        components = {
            'model': self.model,
            'tokenizer': self.tokenizer,
            'processor': self.processor
        }
        
        for _, component in components.items():
            if hasattr(component, 'model_info') and hasattr(component.model_info, 'torch_dtype'):
                component.model_info.torch_dtype = HfConfigFactory.to_torch_dtype(component.model_info.torch_dtype)
    
    def _post_init(self):
        self.args.use_liger_kernel = False
        self.args.resume_only_model = False
        self.args.use_galore = False

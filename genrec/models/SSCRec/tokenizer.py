# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import math
import json
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch
import random
from pathlib import Path
import faiss
from sklearn.decomposition import PCA

from genrec.dataset import AbstractDataset
from genrec.tokenizer import AbstractTokenizer

class RQ_KMeans(torch.nn.Module):
    """
    PRQ / Residual Quantization with grouped codebooks.
    Output code length = num_layers * group
    """
    def __init__(self, num_layers: int, group: int, codebook_size: int, dim: int):
        super().__init__()
        if dim % group != 0:
            raise ValueError(f'dim={dim} must be divisible by group={group}')

        self.num_layers = num_layers
        self.group = group
        self.codebook_size = codebook_size
        self.dim = dim
        self._is_trained = False

        for i in range(self.group):
            setattr(
                self,
                f'codebooks_{i}',
                torch.nn.ParameterList([
                    torch.nn.Parameter(
                        torch.empty(codebook_size, self.dim // self.group),
                        requires_grad=False
                    )
                    for _ in range(num_layers)
                ])
            )

    def train_tokenizer(self, data: torch.Tensor, use_gpu: bool = True, seed: int = 42):
        """
        Train grouped residual quantization codebooks.
        data: [N, dim]
        """
        if use_gpu and not data.is_cuda:
            raise ValueError("use_gpu=True but input data is not on CUDA device")
        if (not use_gpu) and data.is_cuda:
            raise ValueError("use_gpu=False but input data is on CUDA device")

        if data.shape[1] != self.dim:
            raise ValueError(
                f"Input data dimension ({data.shape[1]}) does not match model dimension ({self.dim})."
            )

        sub_vector_dim = self.dim // self.group
        data_all = data.clone()

        for i in range(self.group):
            residuals = data_all[:, i * sub_vector_dim:(i + 1) * sub_vector_dim]

            for layer_idx in range(self.num_layers):
                kmeans = faiss.Kmeans(
                    d=sub_vector_dim,
                    k=self.codebook_size,
                    niter=20,
                    verbose=True,
                    seed=seed + layer_idx
                )

                data_for_faiss = residuals.detach().float().cpu().numpy().astype(np.float32)
                kmeans.train(data_for_faiss)

                codebook_tensor = torch.from_numpy(kmeans.centroids).to(data.device)
                codebooks_layer = getattr(self, f'codebooks_{i}')
                codebooks_layer[layer_idx].data.copy_(codebook_tensor)

                if layer_idx < self.num_layers - 1:
                    indices = torch.cdist(residuals, codebook_tensor).argmin(dim=1)
                    quantized_vectors = codebook_tensor[indices]
                    residuals = residuals - quantized_vectors

        self._is_trained = True

    @torch.no_grad()
    def tokenize(self, data: torch.Tensor) -> torch.Tensor:
        """
        data: [N, dim]
        return: [N, num_layers * group]
        """
        if data.shape[1] != self.dim:
            raise ValueError(
                f"Input data dimension ({data.shape[1]}) does not match model dimension ({self.dim})."
            )

        semantic_ids = []
        sub_vector_dim = self.dim // self.group

        for sample in data:
            sample_ids = []

            for i in range(self.group):
                residuals = sample[i * sub_vector_dim:(i + 1) * sub_vector_dim].unsqueeze(0)
                codebook_list = getattr(self, f'codebooks_{i}')

                for layer_idx in range(self.num_layers):
                    codebook = codebook_list[layer_idx]
                    indices = torch.cdist(residuals, codebook).argmin(dim=1)
                    sample_ids.append(indices)
                    quantized_vectors = codebook[indices]
                    residuals = residuals - quantized_vectors

            semantic_id = torch.cat(sample_ids, dim=0)
            semantic_ids.append(semantic_id)

        return torch.stack(semantic_ids)


class SSCRecTokenizer(AbstractTokenizer):
    """
    An example when "codebook_size == 256, n_codebooks == 32":
        0: padding
        1-256: digit 1
        257-512: digit 2
        ...
        7937-8192: digit 32
        8193: eos

    Args:
        config (dict): The configuration dictionary.
        dataset (AbstractDataset): The dataset object.

    Attributes:
        n_codebook_bits (int): The number of bits for the codebook.
        index_factory (str): The index factory name for the OPQ algorithm.
        item2tokens (dict): A dictionary mapping items to their semantic IDs.
        base_user_id (int): The base user ID.
        n_user_tokens (int): The number of user tokens.
        eos_token (int): The end-of-sequence token.
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        # semantic / cf 分支开关
        self.use_semantic_id = config.get('use_semantic_id', True)
        self.use_cf_id = config.get('use_cf_id', False)

        if not self.use_semantic_id and not self.use_cf_id:
            raise ValueError('At least one of use_semantic_id and use_cf_id must be True.')

        # semantic / cf 各自量化器
        self.semantic_quantizer = config.get('semantic_quantizer', 'opq')  # opq / prq
        self.cf_quantizer = config.get('cf_quantizer', 'prq')  # opq / prq

        # semantic OPQ
        if self.semantic_quantizer == 'opq':
            self.n_codebook_bits = self._get_codebook_bits(config['sem_codebook_size'])
            self.index_factory = f'OPQ{config["sem_n_codebook"]},IVF1,PQ{config["sem_n_codebook"]}x{self.n_codebook_bits}'
        else:
            self.n_codebook_bits = None
            self.index_factory = None

        super(SSCRecTokenizer, self).__init__(config, dataset)
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

        self._check_branch_codebook_size()

        self.item2tokens = self._init_tokenizer(dataset)
        self.eos_token = self.n_digit * self.codebook_size + 1
        self.ignored_label = -100

    @property
    def n_digit(self):
        total_digits = 0

        if self.use_semantic_id:
            if self.semantic_quantizer == 'opq':
                total_digits += self.config['sem_n_codebook']
            elif self.semantic_quantizer == 'prq':
                total_digits += self.config['sem_prq_num_layers'] * self.config['sem_prq_groups']
            else:
                raise ValueError(f'Unsupported semantic_quantizer: {self.semantic_quantizer}')

        if self.use_cf_id:
            if self.cf_quantizer == 'opq':
                total_digits += self.config['cf_n_codebook']
            elif self.cf_quantizer == 'prq':
                total_digits += self.config['cf_prq_num_layers'] * self.config['cf_prq_groups']
            else:
                raise ValueError(f'Unsupported cf_quantizer: {self.cf_quantizer}')

        return total_digits

    @property
    def vocab_size(self) -> int:
        return self.eos_token + 1

    @property
    def codebook_size(self):
        if self.use_semantic_id:
            if self.semantic_quantizer == 'opq':
                return self.config['sem_codebook_size']
            elif self.semantic_quantizer == 'prq':
                return self.config['sem_prq_codebook_size']

        if self.use_cf_id:
            if self.cf_quantizer == 'opq':
                return self.config['cf_codebook_size']
            elif self.cf_quantizer == 'prq':
                return self.config['cf_prq_codebook_size']

        raise ValueError('At least one branch must be enabled.')

    @property
    def max_token_seq_len(self) -> int:
        return self.config['max_item_seq_len']

    def _check_branch_codebook_size(self):
        if not (self.use_semantic_id and self.use_cf_id):
            return

        if self.semantic_quantizer == 'opq':
            sem_k = self.config['sem_codebook_size']
        else:
            sem_k = self.config['sem_prq_codebook_size']

        if self.cf_quantizer == 'opq':
            cf_k = self.config['cf_codebook_size']
        else:
            cf_k = self.config['cf_prq_codebook_size']

        if sem_k != cf_k:
            raise ValueError(
                f'Merged semantic/cf ids require same codebook_size, got sem={sem_k}, cf={cf_k}'
            )

    def _set_prq_seed(self, seed: int):
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    def _get_sem_ids_path(self, dataset: AbstractDataset):
        sent_emb_base = os.path.basename(self.config["sent_emb_model"])

        if self.semantic_quantizer == 'opq':
            filename = f'{sent_emb_base}_{self.index_factory}.sem_ids'
        elif self.semantic_quantizer == 'prq':
            filename = (
                f'{sent_emb_base}_PRQ_'
                f'G{self.config["sem_prq_groups"]}_'
                f'L{self.config["sem_prq_num_layers"]}_'
                f'K{self.config["sem_prq_codebook_size"]}.sem_ids'
            )
        else:
            raise ValueError(f'Unsupported semantic_quantizer: {self.semantic_quantizer}')

        return os.path.join(dataset.cache_dir, 'processed', filename)

    def _get_cf_ids_path(self, dataset: AbstractDataset):
        if self.cf_quantizer == 'opq':
            n_bits = self._get_codebook_bits(self.config['cf_codebook_size'])
            filename = (
                f'cf_OPQ{self.config["cf_n_codebook"]},IVF1,'
                f'PQ{self.config["cf_n_codebook"]}x{n_bits}.cf_ids'
            )
        elif self.cf_quantizer == 'prq':
            filename = (
                f'cf_PRQ_'
                f'G{self.config["cf_prq_groups"]}_'
                f'L{self.config["cf_prq_num_layers"]}_'
                f'K{self.config["cf_prq_codebook_size"]}.cf_ids'
            )
        else:
            raise ValueError(f'Unsupported cf_quantizer: {self.cf_quantizer}')

        return os.path.join(dataset.cache_dir, 'processed', filename)

    def _get_merged_ids_path(self, dataset: AbstractDataset):
        sem_name = os.path.basename(self._get_sem_ids_path(dataset)).replace('.sem_ids', '')
        cf_name = os.path.basename(self._get_cf_ids_path(dataset)).replace('.cf_ids', '')
        filename = f'{sem_name}_{cf_name}.merged_ids'
        return os.path.join(dataset.cache_dir, 'processed', filename)

    def _resolve_final_ids_path(self, sem_ids_path=None, cf_ids_path=None, merged_ids_path=None):
        if self.use_semantic_id and self.use_cf_id:
            return merged_ids_path
        elif self.use_semantic_id:
            return sem_ids_path
        elif self.use_cf_id:
            return cf_ids_path
        else:
            raise ValueError('At least one of use_semantic_id and use_cf_id must be True.')

    def _load_or_encode_semantic_embs(self, dataset: AbstractDataset):
        sent_emb_base = os.path.basename(self.config["sent_emb_model"])
        sent_emb_path = os.path.join(
            dataset.cache_dir, 'processed',
            f'{sent_emb_base}.sent_emb'
        )

        if os.path.exists(sent_emb_path):
            self.log(f'[TOKENIZER] Loading sentence embeddings from {sent_emb_path}...')
            sent_embs = np.fromfile(sent_emb_path, dtype=np.float32).reshape(-1, self.config['sent_emb_dim'])
        else:
            self.log(f'[TOKENIZER] Encoding sentence embeddings...')
            sent_embs = self._encode_sent_emb(dataset, sent_emb_path)

        if self.config['sent_emb_pca'] > 0:
            self.log(f'[TOKENIZER] Applying PCA to sentence embeddings...')
            pca = PCA(n_components=self.config['sent_emb_pca'], whiten=True)
            sent_embs = pca.fit_transform(sent_embs).astype(np.float32)

        if sent_embs.shape[0] != dataset.n_items - 1:
            raise ValueError(
                f'Semantic embedding count mismatch: got {sent_embs.shape[0]}, expected {dataset.n_items - 1}'
            )

        return sent_embs

    def _load_cf_embs(self, dataset: AbstractDataset):
        cf_emb_path = os.path.join(
            dataset.cache_dir,
            'processed',
            f"{self.config['category']}_emb_{self.config['cf_emb']}.npy"
        )

        self.log(f'[TOKENIZER] Loading CF embeddings from {cf_emb_path}...')
        cf_embs = np.load(cf_emb_path).astype(np.float32)

        if cf_embs.dtype == np.object_:
            cf_embs = np.array([np.array(x, dtype=np.float32) for x in cf_embs])

        cf_embs = cf_embs.reshape(-1, self.config['cf_emb'])

        if np.all(cf_embs[0] == 0):
            self.log('[TOKENIZER] Ignoring the first CF embedding vector (assumed to be padding).')
            cf_embs = cf_embs[1:]

        if cf_embs.shape[0] != dataset.n_items - 1:
            raise ValueError(
                f'CF embedding count mismatch: got {cf_embs.shape[0]}, expected {dataset.n_items - 1}'
            )

        return cf_embs

    def _generate_ids_opq_from_embs(
            self,
            embs,
            ids_path,
            train_mask,
            n_codebook,
            codebook_size,
            use_gpu,
            gpu_id,
            branch_name='semantic'
    ):
        import faiss

        n_codebook_bits = self._get_codebook_bits(codebook_size)
        index_factory = f'OPQ{n_codebook},IVF1,PQ{n_codebook}x{n_codebook_bits}'

        if use_gpu:
            res = faiss.StandardGpuResources()
            res.setTempMemory(1024 * 1024 * 512)
            co = faiss.GpuClonerOptions()
            co.useFloat16 = n_codebook >= 56

        faiss.omp_set_num_threads(self.config['faiss_omp_num_threads'])
        index = faiss.index_factory(
            embs.shape[1],
            index_factory,
            faiss.METRIC_INNER_PRODUCT
        )

        self.log(f'[TOKENIZER] Training {branch_name} OPQ index...')
        if use_gpu:
            index = faiss.index_cpu_to_gpu(res, gpu_id, index, co)

        index.train(embs[train_mask])
        index.add(embs)

        if use_gpu:
            index = faiss.index_gpu_to_cpu(index)

        ivf_index = faiss.downcast_index(index.index)
        invlists = faiss.extract_index_ivf(ivf_index).invlists
        ls = invlists.list_size(0)
        pq_codes = faiss.rev_swig_ptr(invlists.get_codes(0), ls * invlists.code_size)
        pq_codes = pq_codes.reshape(-1, invlists.code_size)

        decoded_codes = []
        n_bytes = pq_codes.shape[1]
        for u8code in pq_codes:
            bs = faiss.BitstringReader(faiss.swig_ptr(u8code), n_bytes)
            code = []
            for _ in range(n_codebook):
                code.append(bs.read(n_codebook_bits))
            decoded_codes.append(code)
        decoded_codes = np.array(decoded_codes)

        item2ids = {}
        for i in range(decoded_codes.shape[0]):
            item = self.id2item[i + 1]
            item2ids[item] = tuple(decoded_codes[i].tolist())

        self.log(f'[TOKENIZER] Saving {branch_name} ids to {ids_path}...')
        with open(ids_path, 'w') as f:
            json.dump(item2ids, f)

    def _generate_ids_prq_from_embs(
            self,
            embs,
            ids_path,
            train_mask,
            num_layers,
            groups,
            codebook_size,
            seed,
            use_gpu,
            branch_name='semantic'
    ):
        self.log(f'[TOKENIZER] Generating {branch_name} IDs with PRQ...')
        self._set_prq_seed(seed)

        use_gpu = use_gpu and torch.cuda.is_available()
        device = torch.device(self.config['device'] if use_gpu else 'cpu')

        train_embs = embs[train_mask].astype(np.float32)
        all_embs = embs.astype(np.float32)

        self.log(f'[TOKENIZER] {branch_name} PRQ training items: {train_embs.shape[0]}')
        self.log(f'[TOKENIZER] {branch_name} PRQ all items: {all_embs.shape[0]}')
        self.log(f'[TOKENIZER] {branch_name} PRQ embedding dim: {all_embs.shape[1]}')

        train_embs_tensor = torch.from_numpy(train_embs).float().to(device)
        all_embs_tensor = torch.from_numpy(all_embs).float().to(device)

        tokenizer = RQ_KMeans(
            num_layers=num_layers,
            group=groups,
            codebook_size=codebook_size,
            dim=all_embs.shape[1]
        ).to(device)

        tokenizer.train_tokenizer(
            train_embs_tensor,
            use_gpu=(device.type == 'cuda'),
            seed=seed
        )

        encoded_items = tokenizer.tokenize(all_embs_tensor).cpu().numpy()

        item2ids = {}
        for i in range(encoded_items.shape[0]):
            item = self.id2item[i + 1]
            item2ids[item] = tuple(int(x) for x in encoded_items[i].tolist())

        self.log(f'[TOKENIZER] Saving {branch_name} ids to {ids_path}...')
        with open(ids_path, 'w') as f:
            json.dump(item2ids, f)

    def _generate_semantic_id_opq(self, sent_embs, sem_ids_path, train_mask):
        self._generate_ids_opq_from_embs(
            embs=sent_embs.astype(np.float32),
            ids_path=sem_ids_path,
            train_mask=train_mask,
            n_codebook=self.config['sem_n_codebook'],
            codebook_size=self.config['sem_codebook_size'],
            use_gpu=self.config['sem_opq_use_gpu'],
            gpu_id=self.config['sem_opq_gpu_id'],
            branch_name='semantic'
        )

    def _generate_semantic_id_prq(self, sent_embs, sem_ids_path, train_mask):
        self._generate_ids_prq_from_embs(
            embs=sent_embs,
            ids_path=sem_ids_path,
            train_mask=train_mask,
            num_layers=self.config['sem_prq_num_layers'],
            groups=self.config['sem_prq_groups'],
            codebook_size=self.config['sem_prq_codebook_size'],
            seed=self.config.get('sem_prq_seed', 42),
            use_gpu=self.config.get('sem_prq_use_gpu', True),
            branch_name='semantic'
        )

    def _generate_cf_id_opq(self, cf_embs, cf_ids_path, train_mask):
        self._generate_ids_opq_from_embs(
            embs=cf_embs.astype(np.float32),
            ids_path=cf_ids_path,
            train_mask=train_mask,
            n_codebook=self.config['cf_n_codebook'],
            codebook_size=self.config['cf_codebook_size'],
            use_gpu=self.config.get('cf_opq_use_gpu', self.config.get('opq_use_gpu', False)),
            gpu_id=self.config.get('cf_opq_gpu_id', self.config.get('opq_gpu_id', 0)),
            branch_name='cf'
        )

    def _generate_cf_id_prq(self, cf_embs, cf_ids_path, train_mask):
        self._generate_ids_prq_from_embs(
            embs=cf_embs,
            ids_path=cf_ids_path,
            train_mask=train_mask,
            num_layers=self.config['cf_prq_num_layers'],
            groups=self.config['cf_prq_groups'],
            codebook_size=self.config['cf_prq_codebook_size'],
            seed=self.config.get('cf_prq_seed', 42),
            use_gpu=self.config.get('cf_prq_use_gpu', True),
            branch_name='cf'
        )

    def _merge_two_id_dicts(self, base: dict, other: dict) -> dict:
        merged = {}
        for k, base_codes in base.items():
            if k in other:
                merged[k] = list(base_codes) + list(other[k])
            else:
                merged[k] = list(base_codes)
        return merged



    def _encode_sent_emb(self, dataset: AbstractDataset, output_path: str):
        """
        Encodes the sentence embeddings for the given dataset and saves them to the specified output path.

        Args:
            dataset (AbstractDataset): The dataset containing the sentences to encode.
            output_path (str): The path to save the encoded sentence embeddings.

        Returns:
            numpy.ndarray: The encoded sentence embeddings.
        """
        assert self.config['metadata'] == 'sentence', \
            'TIGERTokenizer only supports sentence metadata.'

        meta_sentences = [] # 1-base, meta_sentences[0] -> item_id = 1
        for i in range(1, dataset.n_items):
            meta_sentences.append(dataset.item2meta[dataset.id_mapping['id2item'][i]])

        if 'sentence-transformers' in self.config['sent_emb_model']:
            sent_emb_model = SentenceTransformer(
                self.config['sent_emb_model']
            ).to(self.config['device'])

            sent_embs = sent_emb_model.encode(
                meta_sentences,
                convert_to_numpy=True,
                batch_size=self.config['sent_emb_batch_size'],
                show_progress_bar=True,
                device=self.config['device']
            )
        elif 'text-embedding-3' in self.config['sent_emb_model']:
            from openai import OpenAI
            client = OpenAI(api_key=self.config['openai_api_key'])

            sent_embs = []
            for i in tqdm(range(0, len(meta_sentences), self.config['sent_emb_batch_size']), desc='Encoding'):
                try:
                    responses = client.embeddings.create(
                        input=meta_sentences[i: i + self.config['sent_emb_batch_size']],
                        model=self.config['sent_emb_model']
                    )
                except:
                    self.log(f'[TOKENIZER] Failed to encode sentence embeddings for {i} - {i + self.config["sent_emb_batch_size"]}')
                    batch = meta_sentences[i: i + self.config['sent_emb_batch_size']]

                    from genrec.utils import num_tokens_from_string
                    new_batch = []
                    for sent in batch:
                        n_tokens = num_tokens_from_string(sent, 'cl100k_base')
                        if n_tokens < 8192:
                            new_batch.append(sent)
                        else:
                            n_chars = 8192 / n_tokens * len(sent) - 100
                            new_batch.append(sent[:int(n_chars)])

                    self.log(f'[TOKENIZER] Retrying with {len(new_batch)} sentences')
                    responses = client.embeddings.create(
                        input=new_batch,
                        model=self.config['sent_emb_model']
                    )

                for response in responses.data:
                    sent_embs.append(response.embedding)
            sent_embs = np.array(sent_embs, dtype=np.float32)

        sent_embs.tofile(output_path)
        return sent_embs

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        """
        Get a boolean mask indicating which items are used for training.

        Args:
            dataset (AbstractDataset): The dataset containing the item sequences.

        Returns:
            np.ndarray: A boolean mask indicating which items are used for training.
        """
        items_for_training = set()
        for item_seq in dataset.split_data['train']['item_seq']:
            for item in item_seq:
                items_for_training.add(item)
        self.log(f'[TOKENIZER] Items for training: {len(items_for_training)} of {dataset.n_items - 1}')
        mask = np.zeros(dataset.n_items - 1, dtype=bool)
        for item in items_for_training:
            mask[dataset.item2id[item] - 1] = True
        return mask


    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        """
        Converts semantic IDs to tokens.

        Args:
            item2sem_ids (dict): A dictionary mapping items to their corresponding semantic IDs.

        Returns:
            dict: A dictionary mapping items to their corresponding tokens.
        """
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_digit):
                # "+ 1" as 0 is reserved for padding
                tokens[digit] += self.codebook_size * digit + 1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids

    def _init_tokenizer(self, dataset: AbstractDataset):
        sem_ids_path = self._get_sem_ids_path(dataset) if self.use_semantic_id else None
        cf_ids_path = self._get_cf_ids_path(dataset) if self.use_cf_id else None
        merged_ids_path = self._get_merged_ids_path(dataset) if (self.use_semantic_id and self.use_cf_id) else None

        training_item_mask = self._get_items_for_training(dataset)

        # 1) semantic branch
        if self.use_semantic_id and not os.path.exists(sem_ids_path):
            sent_embs = self._load_or_encode_semantic_embs(dataset)

            if self.semantic_quantizer == 'opq':
                self._generate_semantic_id_opq(sent_embs, sem_ids_path, training_item_mask)
            elif self.semantic_quantizer == 'prq':
                self._generate_semantic_id_prq(sent_embs, sem_ids_path, training_item_mask)
            else:
                raise ValueError(f'Unsupported semantic_quantizer: {self.semantic_quantizer}')

        # 2) cf branch
        if self.use_cf_id and not os.path.exists(cf_ids_path):
            cf_embs = self._load_cf_embs(dataset)

            if self.cf_quantizer == 'opq':
                self._generate_cf_id_opq(cf_embs, cf_ids_path, training_item_mask)
            elif self.cf_quantizer == 'prq':
                self._generate_cf_id_prq(cf_embs, cf_ids_path, training_item_mask)
            else:
                raise ValueError(f'Unsupported cf_quantizer: {self.cf_quantizer}')

        # 3) merge branch
        if self.use_semantic_id and self.use_cf_id and not os.path.exists(merged_ids_path):
            sem_item2ids = json.load(open(sem_ids_path, 'r'))
            cf_item2ids = json.load(open(cf_ids_path, 'r'))
            merged_item2ids = self._merge_two_id_dicts(sem_item2ids, cf_item2ids)

            self.log(f'[TOKENIZER] Saving merged IDs to {merged_ids_path}...')
            with open(merged_ids_path, 'w') as f:
                json.dump(merged_item2ids, f)

        # 4) resolve final ids
        final_ids_path = self._resolve_final_ids_path(
            sem_ids_path=sem_ids_path,
            cf_ids_path=cf_ids_path,
            merged_ids_path=merged_ids_path
        )

        self.log(f'[TOKENIZER] Loading final IDs from {final_ids_path}...')
        item2sem_ids = json.load(open(final_ids_path, 'r'))
        item2tokens = self._sem_ids_to_tokens(item2sem_ids)

        return item2tokens

    def _tokenize_first_n_items(self, item_seq: list) -> tuple:
        """
        Tokenizes the first n items in the given item_seq.
        The losses for the first n items can be computed by only forwarding once.

        Args:
            item_seq (list): The item sequence that contains the first n items.

        Returns:
            tuple: A tuple containing the tokenized input_ids, attention_mask, labels, and seq_lens.
        """
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens

        pad_lens = self.max_token_seq_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)

        labels = [self.item2id[item] for item in item_seq[1:]]
        labels.extend([self.ignored_label] * pad_lens)

        return input_ids, attention_mask, labels, seq_lens

    def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
        """
        Tokenizes the later items in the item sequence.
        Only the last one items are used as the target item.

        Args:
            item_seq (list): The item sequence.

        Returns:
            tuple: A tuple containing the tokenized input IDs, attention mask, labels, and seq_lens.
        """
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens
        labels = [self.ignored_label] * seq_lens
        labels[-1] = self.item2id[item_seq[-1]]

        pad_lens = self.max_token_seq_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)
        if pad_labels:
            labels.extend([self.ignored_label] * pad_lens)

        return input_ids, attention_mask, labels, seq_lens

    def tokenize_function(self, example: dict, split: str) -> dict:
        """
        Tokenizes the input example based on the specified split.

        Args:
            example (dict): The input example containing the item sequence.
            split (str): The split type ('train' or 'val' or 'test').

        Returns:
            dict: A dictionary containing the tokenized input, attention mask, and labels.
        """
        max_item_seq_len = self.config['max_item_seq_len']
        item_seq = example['item_seq'][0]
        if split == 'train':
            n_return_examples = max(len(item_seq) - max_item_seq_len, 1)

            # Tokenize the first n items if len(item_seq) <= max_item_seq_len + 1
            input_ids, attention_mask, labels, seq_lens = self._tokenize_first_n_items(
                # Add 1 as the target item is not included in the input sequence
                item_seq=item_seq[:min(len(item_seq), max_item_seq_len + 1)]
            )
            all_input_ids, all_attention_mask, all_labels, all_seq_lens = \
                [input_ids], [attention_mask], [labels], [seq_lens]

            # Tokenize the later items if len(item_seq) > max_item_seq_len + 1
            for i in range(1, n_return_examples):
                cur_item_seq = item_seq[i:i+max_item_seq_len+1]
                input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(cur_item_seq)
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)

            return {
                'input_ids': all_input_ids,
                'attention_mask': all_attention_mask,
                'labels': all_labels,
                'seq_lens': all_seq_lens,
            }
        else:
            input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                item_seq=item_seq[-(max_item_seq_len+1):],
                pad_labels=False
            )
            return {
                'input_ids': [input_ids],
                'attention_mask': [attention_mask],
                'labels': [labels[-1:]],
                'seq_lens': [seq_lens]
            }

    def tokenize(self, datasets: dict) -> dict:
        """
        Tokenizes the given datasets.

        Args:
            datasets (dict): A dictionary of datasets to tokenize.

        Returns:
            dict: A dictionary of tokenized datasets.
        """
        tokenized_datasets = {}
        for split in datasets:
            tokenized_datasets[split] = datasets[split].map(
                lambda t: self.tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=self.config['num_proc'],
                desc=f'Tokenizing {split} set: '
            )

        for split in datasets:
            tokenized_datasets[split].set_format(type='torch')

        return tokenized_datasets

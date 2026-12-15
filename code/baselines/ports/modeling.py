"""Paper-equation PORTS loss, trainable retriever, and frozen target scorer.

This is an independent implementation of PORTS (EMNLP 2025), Eq. 1--5.
The public implementation's KL helper reverses the paper's printed direction;
we explicitly use the paper's KL(P_R || Q_G), and record this choice in runs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F


def ports_loss(similarity, teacher_loglikelihood, gamma=0.5, beta=0.5, preference_weight=0.3):
    """Each row holds [positive, negative_1, ...]; teacher values are mean log p(y)."""
    if (
        similarity.ndim != 2
        or similarity.shape != teacher_loglikelihood.shape
        or similarity.shape[1] < 2
    ):
        raise ValueError("Expected matching B x (1 + negatives) score matrices")
    if gamma <= 0 or beta <= 0 or preference_weight < 0:
        raise ValueError("Invalid loss temperatures or preference weight")
    log_p = F.log_softmax(similarity.float() / gamma, dim=-1)
    log_q = F.log_softmax(teacher_loglikelihood.detach().float() / beta, dim=-1)
    # PyTorch kl_div argument order is deliberately avoided here.
    kl = (log_p.exp() * (log_p - log_q)).sum(-1).mean()
    stable_log_p = log_p.clamp(max=-torch.finfo(log_p.dtype).eps)
    log_odds = stable_log_p - torch.log(-torch.expm1(stable_log_p))
    # Paper Eq.5 sums over negatives; average only across query-positive instances.
    preference = -F.logsigmoid(log_odds[:, :1] - log_odds[:, 1:]).sum(-1).mean()
    loss = kl + preference_weight * preference
    if not torch.isfinite(loss):
        raise FloatingPointError("PORTS loss became nonfinite")
    return loss, {"kl": float(kl.detach()), "preference": float(preference.detach())}


class Retriever(torch.nn.Module):
    """Shared encoder with normalized CLS pooling, as in the PORTS BGE setting."""

    def __init__(self, path, device, max_length=512, local_files_only=True):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=local_files_only)
        self.encoder = AutoModel.from_pretrained(path, local_files_only=local_files_only).to(device)
        self.device_name = str(device)
        self.max_length = max_length
        self._embedding_length_cache = {}
        self._embedding_length_signature = (id(self.tokenizer), self.max_length)
        # Plain containers deliberately keep inference replicas out of parameters(),
        # the optimizer, state_dict(), and the saved retriever checkpoint.
        self._embedding_workers = []

    def set_embedding_devices(self, devices):
        """Use extra devices only for eval embeddings; keep complete batches intact."""
        devices = [str(torch.device(d)) for d in devices]
        if not devices or devices[0] != str(torch.device(self.device_name)):
            raise ValueError("First embedding device must be the trainable encoder device")
        if len(set(devices)) != len(devices):
            raise ValueError("Embedding devices must be distinct")
        workers = []
        for device in devices[1:]:
            encoder = copy.deepcopy(self.encoder).to(device).eval().requires_grad_(False)
            # Fast tokenizers have mutable truncation settings; never share one
            # tokenizer between simultaneous threads.
            workers.append((device, encoder, copy.deepcopy(self.tokenizer)))
        self._embedding_workers = workers

    @staticmethod
    @torch.no_grad()
    def _embed_batches(encoder, tokenizer, device, max_length, texts, batches, output_device):
        result = []
        # no_grad is thread local, so it must be entered in each worker.
        for batch_index, indices in batches:
            inputs = tokenizer(
                [texts[j] for j in indices],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            hidden = encoder(**inputs).last_hidden_state[:, 0]
            value = F.normalize(hidden.float(), p=2, dim=-1).to(output_device)
            result.append((batch_index, value))
        return result

    def forward(self, texts):
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device_name)
        hidden = self.encoder(**inputs).last_hidden_state[:, 0]
        return F.normalize(hidden.float(), p=2, dim=-1)

    @torch.no_grad()
    def embed(self, texts, batch_size=64, output_device="cpu"):
        """Encode length-sorted evaluation batches, restoring the original order.

        Only padding work changes. The training forward path and minibatch order
        are untouched. Lengths use this tokenizer's actual truncated token stream
        and are cached because corpus/query text and tokenizer stay fixed across
        hard-negative refreshes. FP32 kernels can still differ at roundoff level
        when padding shapes change; exact bitwise equality is not promised.
        """
        if not texts or batch_size < 1:
            raise ValueError("Embedding requires nonempty texts and a positive batch size")
        signature = (id(self.tokenizer), self.max_length)
        if getattr(self, "_embedding_length_signature", None) != signature:
            self._embedding_length_cache = {}
            self._embedding_length_signature = signature
        cache = self._embedding_length_cache
        missing = list(dict.fromkeys(text for text in texts if text not in cache))
        for start in range(0, len(missing), 1024):
            chunk = missing[start : start + 1024]
            lengths = self.tokenizer(
                chunk, padding=False, truncation=True, max_length=self.max_length, return_length=True
            )["length"]
            cache.update(zip(chunk, lengths))
        order = sorted(range(len(texts)), key=lambda i: (cache[texts[i]], i))
        was_training = self.training
        self.eval()
        try:
            workers = [(self.device_name, self.encoder, self.tokenizer)] + self._embedding_workers
            if len(workers) == 1:
                outputs = [
                    self([texts[j] for j in order[i : i + batch_size]]).to(output_device)
                    for i in range(0, len(order), batch_size)
                ]
            else:
                for device, encoder, _ in self._embedding_workers:
                    encoder.load_state_dict(self.encoder.state_dict())
                    encoder.eval()
                    if torch.device(device).type == "cuda":
                        torch.cuda.synchronize(device)
                # Distribute existing whole batches, not individual examples. This
                # preserves padding shapes and balances adjacent length buckets.
                batches = list(
                    enumerate([order[i : i + batch_size] for i in range(0, len(order), batch_size)])
                )
                with ThreadPoolExecutor(max_workers=len(workers)) as pool:
                    futures = [
                        pool.submit(
                            self._embed_batches,
                            encoder,
                            tokenizer,
                            device,
                            self.max_length,
                            texts,
                            batches[i :: len(workers)],
                            output_device,
                        )
                        for i, (device, encoder, tokenizer) in enumerate(workers)
                    ]
                    indexed = [item for future in futures for item in future.result()]
                outputs = [value for _, value in sorted(indexed, key=lambda x: x[0])]
            ordered = torch.cat(outputs, dim=0)
            inverse = torch.empty(len(order), dtype=torch.long, device=ordered.device)
            inverse[torch.tensor(order, dtype=torch.long, device=ordered.device)] = torch.arange(
                len(order), device=ordered.device
            )
            return ordered[inverse]
        finally:
            self.train(was_training)

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def teacher_tokens(tokenizer, query, documentation, target, max_length=1024, query_budget=512):
    """Keep all target tokens; context truncation is explicit and counted.

    Each candidate sees the same capped query. Documentation is right-truncated
    to the remaining budget. The target is an observed canonical tool ID, without
    fabricated call arguments. Completion target alone contributes likelihood.
    """
    if max_length < 128 or query_budget < 1:
        raise ValueError("Teacher context budget is too small")
    encode = lambda x: tokenizer.encode(x, add_special_tokens=False)
    query_ids, doc_ids, target_ids = encode(query), encode(documentation), encode(target)
    if not target_ids:
        raise ValueError("Empty teacher target")
    original_q, original_d = len(query_ids), len(doc_ids)
    query_ids = query_ids[:query_budget]
    instruction = (
        "Select a tool for the user task using the supplied tool documentation. "
        "Return only the exact tool identifier.\n\nTool documentation:\n"
    )

    def render(qids, dids):
        content = instruction + tokenizer.decode(dids, skip_special_tokens=False)
        qtext = tokenizer.decode(qids, skip_special_tokens=False)
        if getattr(tokenizer, "chat_template", None):
            messages = [{"role": "system", "content": content}, {"role": "user", "content": qtext}]
            return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        # Base teachers can score the same fixed completion format if no chat template exists.
        return encode(content + "\n\nUser task:\n" + qtext + "\n\nTool identifier:\n")

    # Prefer preserving the capped query; first shrink documentation, then query if necessary.
    prefix = render(query_ids, doc_ids)
    while len(prefix) + len(target_ids) > max_length:
        overflow = len(prefix) + len(target_ids) - max_length
        if doc_ids:
            doc_ids = doc_ids[: max(0, len(doc_ids) - overflow - 4)]
        elif len(query_ids) > 1:
            query_ids = query_ids[: max(1, len(query_ids) - overflow - 4)]
        else:
            raise ValueError("Target and instruction exceed teacher context budget")
        prefix = render(query_ids, doc_ids)
    if not prefix:
        raise ValueError("Teacher prompt is empty")
    return (
        prefix + target_ids,
        len(prefix),
        {
            "query_original_tokens": original_q,
            "query_kept_tokens": len(query_ids),
            "doc_original_tokens": original_d,
            "doc_kept_tokens": len(doc_ids),
            "target_tokens": len(target_ids),
        },
    )


class FrozenTeacher:
    def __init__(
        self,
        path,
        device,
        cache_path,
        max_length=1024,
        query_budget=512,
        batch_size=4,
        dtype="bfloat16",
        local_files_only=True,
        load_in_4bit=False,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=local_files_only)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {"local_files_only": local_files_only, "torch_dtype": getattr(torch, dtype)}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=getattr(torch, dtype),
            )
            kwargs["device_map"] = {"": device}
        self.model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        if not load_in_4bit:
            self.model.to(device)
        if self.model.config.model_type not in {"llama", "qwen2"}:
            raise ValueError(
                "Masked-logit scorer supports Llama/Qwen2 only; other heads need explicit handling"
            )
        self.model.eval().requires_grad_(False)
        self.device = device
        self.max_length, self.query_budget, self.batch_size = max_length, query_budget, batch_size
        model_path = Path(path)
        assets = (
            [
                (str(p.relative_to(model_path)), p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(model_path.rglob("*"))
                if p.is_file()
            ]
            if model_path.exists()
            else []
        )
        identity = {
            "model_path": str(model_path.resolve()),
            "config": self.model.config.to_dict(),
            "weight_file_metadata": assets,
            "dtype": dtype,
            "load_in_4bit": load_in_4bit,
            "prompt_version": "ports_identifier_v1",
        }
        self.identity = identity
        self.identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS likelihood (key TEXT PRIMARY KEY, value REAL NOT NULL)"
        )
        self.stats = {
            "requests": 0,
            "cache_hits": 0,
            "computed": 0,
            "query_truncated": 0,
            "doc_truncated": 0,
        }

    @torch.no_grad()
    def _score(self, sequences, starts):
        width = max(map(len, sequences))
        ids = torch.full(
            (len(sequences), width), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device
        )
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(sequences):
            ids[i, : len(seq)] = torch.tensor(seq, device=self.device)
            mask[i, : len(seq)] = 1
        # Avoid materializing B*context*vocabulary logits. These supported models
        # have a plain LM head: project only hidden states predicting target tokens.
        hidden = self.model.base_model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        rows, positions, targets = [], [], []
        lengths = []
        for i, (seq, start) in enumerate(zip(sequences, starts)):
            length = len(seq) - start
            lengths.append(length)
            rows.extend([i] * length)
            positions.extend(range(start - 1, len(seq) - 1))
            targets.extend(seq[start:])
        selected = hidden[
            torch.tensor(rows, device=self.device), torch.tensor(positions, device=self.device)
        ]
        logits = self.model.get_output_embeddings()(selected).float()
        targets = torch.tensor(targets, device=self.device)
        logp = logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)
        values = [float(part.mean()) for part in logp.split(lengths)]
        if not all(__import__("math").isfinite(x) for x in values):
            raise FloatingPointError("Teacher likelihood is nonfinite")
        return values

    def score(self, queries, documents, targets):
        if not (len(queries) == len(documents) == len(targets)):
            raise ValueError("Teacher inputs have different lengths")
        result = [None] * len(queries)
        missing = []
        for i, (q, d, y) in enumerate(zip(queries, documents, targets)):
            ids, start, stats = teacher_tokens(
                self.tokenizer, q, d, y, self.max_length, self.query_budget
            )
            self.stats["requests"] += 1
            self.stats["query_truncated"] += int(
                stats["query_kept_tokens"] < stats["query_original_tokens"]
            )
            self.stats["doc_truncated"] += int(stats["doc_kept_tokens"] < stats["doc_original_tokens"])
            key = hashlib.sha256((self.identity_hash + json.dumps([ids, start])).encode()).hexdigest()
            cached = self.db.execute("SELECT value FROM likelihood WHERE key=?", (key,)).fetchone()
            if cached:
                result[i] = cached[0]
                self.stats["cache_hits"] += 1
            else:
                missing.append((i, key, ids, start))
        for offset in range(0, len(missing), self.batch_size):
            batch = missing[offset : offset + self.batch_size]
            values = self._score([x[2] for x in batch], [x[3] for x in batch])
            for (i, key, _, _), value in zip(batch, values):
                result[i] = value
                self.db.execute("INSERT OR REPLACE INTO likelihood VALUES (?,?)", (key, value))
                self.stats["computed"] += 1
            self.db.commit()
        return result


def hard_negative_indices(query_embeddings, corpus_embeddings, rows, id_to_index, n):
    """Return nearest nonpositive tools; all known positives are excluded."""
    if n < 1:
        raise ValueError("At least one hard negative is required")
    scores = query_embeddings @ corpus_embeddings.T
    for i, row in enumerate(rows):
        excluded = [id_to_index[x] for x in row["known_positive_ids"]]
        if len(id_to_index) - len(excluded) < n:
            raise ValueError("Not enough negatives after excluding known positives")
        scores[i, excluded] = -torch.inf
    return torch.topk(scores, n, dim=-1, sorted=True).indices.cpu().tolist()

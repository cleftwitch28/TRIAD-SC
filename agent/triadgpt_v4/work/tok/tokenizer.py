import json

import tiktoken


class TriadTokenizer:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        ranks = {bytes.fromhex(h): int(i) for i, h in d["vocab"].items()}
        self.special = d["special_tokens"]
        self.enc = tiktoken.Encoding(
            name="triad_bpe",
            pat_str=d["pattern"],
            mergeable_ranks=ranks,
            special_tokens=self.special,
        )
        self.eot = self.special["<|endoftext|>"]
        self.n_vocab = self.enc.n_vocab

    def encode(self, text, allow_special=False):
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode_ordinary(text)

    def encode_batch(self, texts):
        return self.enc.encode_ordinary_batch(texts)

    def decode(self, ids):
        return self.enc.decode(ids)

"""agx_corpus.py <out.txt> [tokens]: AgentX-like text (aiperf's CodingContentGenerator corpus, random 64-token blocks,
as the weka trace loader replays), decoded with the model's tokenizer; run in the agentx-bench runtime venv."""
import os, random, sys
from aiperf.common.tokenizer import Tokenizer
from aiperf.config.dataset.content import PromptConfig
from aiperf.dataset.generator.coding_content import CodingContentGenerator
from aiperf.common import random_generator as _rg
_rg.init(0)
tok = Tokenizer.from_pretrained(os.environ["MODEL_DIR"])
g = CodingContentGenerator(config=PromptConfig(), tokenizer=tok)
corpus, n = g._tokenized_corpus, g._corpus_size
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1_500_000
rng = random.Random(7)
out = open(sys.argv[1], "w")
for _ in range(N // 4096):
    toks = []
    for _ in range(64):
        s = rng.randrange(n)
        b = corpus[s:s + 64]
        toks += b if len(b) == 64 else b + corpus[:64 - len(b)]
    out.write(tok.decode(toks))
out.close()

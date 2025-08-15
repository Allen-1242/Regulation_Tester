import os
from uscode_core import Config
from uscode_subset import subset_records
from uscode_index_search import build_indices_from_subset, search_with_indices

cfg = Config(
    inpath="uscode_subsections_clean.jsonl.xz",
    title_whitelist={"18"},
    section_whitelist=None,
    require_subsection=False,
    max_records=None  # set None for full Title 18
)

subset = subset_records(cfg)
print("subset:", len(subset))

paths = build_indices_from_subset(
    subset,
    out_prefix="title18_v1",
    api_key=os.getenv("VOYAGE_API_KEY"),
    model="voyage-law-2",
    batch_size=128
)

hits = search_with_indices(
    "wire fraud",
    paths,
    api_key=os.getenv("VOYAGE_API_KEY"),
    model="voyage-law-2",
    topk=5
)
for h in hits:
    print(f'{h["score"]:.3f}  {h["title"]} {h["section"]} {h["subsection"]}  {h["preview"]}')

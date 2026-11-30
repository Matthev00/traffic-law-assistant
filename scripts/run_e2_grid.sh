#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-qwen-9b-q4}"
LIMIT_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

for chunking in recursive structural; do
  if [[ "$chunking" == "recursive" ]]; then top_k=5; else top_k=10; fi
  for search in bm25 bm25_pl dense hybrid hybrid_pl; do
    stage="e2-${chunking}-${search}"
    echo "=== ${stage} (top-${top_k}) ==="
    QDRANT_COLLECTION="chunks_${chunking}" QDRANT_TOP_K="$top_k" QDRANT_SEARCH="$search" \
      uv run tla eval run --stage "$stage" --models "$MODEL" "${LIMIT_ARGS[@]}"
  done
done

echo "=== e2-structural-hybrid_pl-filter (top-10) ==="
QDRANT_COLLECTION="chunks_structural" QDRANT_TOP_K=10 QDRANT_SEARCH="hybrid_pl" QDRANT_SIGN_FILTER=true \
  uv run tla eval run --stage "e2-structural-hybrid_pl-filter" --models "$MODEL" "${LIMIT_ARGS[@]}"

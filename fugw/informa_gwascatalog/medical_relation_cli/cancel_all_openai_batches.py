#!/usr/bin/env python3

from openai import OpenAI

client = OpenAI()

# 完了していないBatchのうち、キャンセルを試みるステータス
ACTIVE_STATUSES = {
    "validating",
    "in_progress",
    "finalizing",
}

cancelled = 0
failed = 0
skipped = 0

# OpenAI Python SDKでは、ページオブジェクトを反復すると
# 次ページを含めてBatchを順番に取得できます。
for batch in client.batches.list(limit=100):
    batch_id = batch.id
    status = batch.status

    if status not in ACTIVE_STATUSES:
        print(f"[SKIP]   {batch_id}: status={status}")
        skipped += 1
        continue

    try:
        result = client.batches.cancel(batch_id)
        print(
            f"[CANCEL] {batch_id}: "
            f"{status} -> {result.status}"
        )
        cancelled += 1
    except Exception as exc:
        print(
            f"[ERROR]  {batch_id}: "
            f"status={status}, error={exc}"
        )
        failed += 1

print()
print("Summary")
print(f"  cancellation requested: {cancelled}")
print(f"  failed:                 {failed}")
print(f"  skipped:                {skipped}")
-- Nsight Systems 2025.3.2. Select CPU API activity inside the NVTX range.
-- The final metrics transfer, stream wait, and profiler shutdown are outside.
.bail on
.headers on
CREATE TEMP VIEW enqueue AS
    SELECT start, end, text FROM NVTX_EVENTS WHERE text LIKE '% PPO enqueue';
SELECT e.text, i.value AS api, count(*) AS calls
    FROM CUPTI_ACTIVITY_KIND_RUNTIME t
    JOIN StringIds i ON i.id = t.nameId
    JOIN enqueue e ON t.start BETWEEN e.start AND e.end GROUP BY 1, 2;
SELECT count(*) AS synchronizations FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION t
    JOIN enqueue e ON t.start BETWEEN e.start AND e.end;

-- Peak CUDA allocations observed for this process, excluding host pages.
-- Include caching allocators, library allocations and device statics.
WITH samples AS (
    SELECT sum(CASE WHEN memoryOperationType = 0 THEN bytes ELSE -bytes END)
           OVER (ORDER BY start) AS allocated
    FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE memKind IN (2, 3, 4, 5, 6)
)
SELECT max(allocated) AS peak_cuda_bytes FROM samples;

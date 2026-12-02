"""
10. CACHE, RATE LIMIT & JOB STORE.

Fixed: the original connected to Redis but never used it. Now, when REDIS_URL is set (or a client is passed in),
the answer cache, rate limiter and job records really live in Redis, so they survive restarts and are shared
between API replicas. Without Redis it falls back to the in-memory dicts (single process only).

NOTE: the upload *queue* itself and the search indexes are still in-process (see README): run ONE api replica
until documents/vectors move to Postgres+pgvector and files to S3.
"""
import hashlib
import json
import time
from collections import defaultdict, deque


class CacheAndQueue:
    def __init__(self, redis_url: str = "", ttl: int = 300, rate_per_min: int = 60, redis_client=None):
        self.ttl = ttl
        self.rate_per_min = rate_per_min
        self._redis = redis_client
        if self._redis is None and redis_url:
            try:
                import redis  # type: ignore[import-not-found]

                self._redis = redis.Redis.from_url(redis_url, decode_responses=True)
                self._redis.ping()
            except Exception:
                self._redis = None
        self._cache: dict[str, tuple[float, dict]] = {}
        self._jobs: dict[str, dict] = {}
        self._rates: dict[str, deque[float]] = defaultdict(deque)
        self._version = 1
        self.hits = 0
        self.misses = 0

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    # ---- rate limiting ----
    def allow_request(self, user_id: str) -> bool:
        now = time.time()
        if self._redis is not None:
            key = f"rag:rate:{user_id}:{int(now // 60)}"
            n = self._redis.incr(key)
            if n == 1:
                self._redis.expire(key, 75)
            return int(n) <= self.rate_per_min
        bucket = self._rates[user_id]
        while bucket and bucket[0] < now - 60:
            bucket.popleft()
        if len(bucket) >= self.rate_per_min:
            return False
        bucket.append(now)
        return True

    # ---- answer cache ----
    def _current_version(self) -> int:
        if self._redis is not None:
            v = self._redis.get("rag:cache:version")
            return int(v) if v else 0   # absent key = 0, so the first INCR (-> 1) really changes the version
        return self._version

    def bump_version(self) -> None:
        if self._redis is not None:
            self._redis.incr("rag:cache:version")
        self._version += 1
        self._cache.clear()

    def _key(self, company: str, roles: set[str], mode: str, scan: str, query: str, hist_sig: str = "") -> str:
        raw = json.dumps({"v": self._current_version(), "co": company, "roles": sorted(roles), "m": mode, "s": scan,
                          "q": " ".join(query.lower().split()), "h": hist_sig}, sort_keys=True)
        return "rag:ans:" + hashlib.sha256(raw.encode()).hexdigest()

    def get_answer(self, company: str, roles: set[str], mode: str, scan: str, query: str, hist_sig: str = "") -> dict | None:
        k = self._key(company, roles, mode, scan, query, hist_sig=hist_sig)
        if self._redis is not None:
            raw = self._redis.get(k)
            if raw:
                self.hits += 1
                return json.loads(raw)
            self.misses += 1
            return None
        entry = self._cache.get(k)
        if entry and entry[0] > time.time():
            self.hits += 1
            return entry[1]
        self._cache.pop(k, None)
        self.misses += 1
        return None

    def set_answer(self, company: str, roles: set[str], mode: str, scan: str, query: str, result: dict, hist_sig: str = "") -> None:
        k = self._key(company, roles, mode, scan, query, hist_sig=hist_sig)
        if self._redis is not None:
            self._redis.setex(k, self.ttl, json.dumps(result, default=str))
        else:
            self._cache[k] = (time.time() + self.ttl, result)

    # ---- job records ----
    def save_job(self, job: dict) -> dict:
        if self._redis is not None:
            self._redis.set(f"rag:job:{job['id']}", json.dumps(job, default=str), ex=7 * 86400)
            self._redis.zadd("rag:jobs", {job["id"]: float(job.get("created_at", time.time()))})
        else:
            self._jobs[job["id"]] = dict(job)
        return job

    def get_job(self, job_id: str) -> dict | None:
        if self._redis is not None:
            raw = self._redis.get(f"rag:job:{job_id}")
            return json.loads(raw) if raw else None
        return self._jobs.get(job_id)

    def update_job(self, job_id: str, **fields) -> dict | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        job.update(fields, updated_at=time.time())
        if self._redis is not None:
            self._redis.set(f"rag:job:{job_id}", json.dumps(job, default=str), ex=7 * 86400)
        else:
            self._jobs[job_id] = job
        return job

    def list_jobs(self) -> list[dict]:
        if self._redis is not None:
            ids = self._redis.zrevrange("rag:jobs", 0, 199)
            raws = [self._redis.get(f"rag:job:{i}") for i in ids]
            return [json.loads(r) for r in raws if r]
        return sorted(self._jobs.values(), key=lambda j: -float(j.get("created_at", 0)))

import asyncio
import re
import time

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Tencent Finance Realtime Quote & Kline HTTP API (With TTL Cache)")

# 允许预览器（浏览器环境）跨域访问；模拟器/真机走原生 http，不受 CORS 限制
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TENCENT_QUOTE_URL = "https://qt.gtimg.cn/q="
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
PATTERN = re.compile(r'v_([a-zA-Z0-9_]+)="(.*?)";')
CACHE_TTL_SECONDS = 3.0
KLINE_CACHE_TTL_SECONDS = 60.0  # 历史K线变化慢，缓存1分钟；盘中最新一根最多滞后60秒

# 内存缓存结构：{normalized_symbol: (expire_at_monotonic, parsed_item_dict)}
_quote_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = asyncio.Lock()

# K线内存缓存结构：{f"{symbol}:{period}:{count}": (expire_at_monotonic, rows)}
_kline_cache: dict[str, tuple[float, list[dict]]] = {}
_kline_lock = asyncio.Lock()

EASTMONEY_LIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
# 沪深A股（沪深主板/创业板/科创板）+ 北交所；fs 值含 "+"，httpx params 会编码为 %2B
STOCKS_FS = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048"
STOCKS_CACHE_TTL_SECONDS = 24 * 3600.0  # 股票清单只随新股上市/退市变化，缓存24小时
STOCKS_PAGE_SIZE = 100  # 东财单页上限实测100，传更大值会被静默截断
STOCKS_CONCURRENCY = 8  # 分页拉取并发数

# 全A股清单缓存：(expire_at_monotonic, rows) 或 None
_stocks_cache = None
_stocks_lock = asyncio.Lock()


def _normalize_code(code: str) -> str:
    """把 600519 / 600519.SH / sh600519 / 000858.SZ 统一成 sh600519 / sz000858 / bj430047"""
    code = code.strip().lower()
    if code.startswith(("sh", "sz", "bj")):
        return code
    bare = code.split(".")[0]
    if bare.startswith(("6", "9")):
        return f"sh{bare}"
    if bare.startswith(("4", "8")):
        return f"bj{bare}"
    return f"sz{bare}"


def parse_tencent_line(symbol: str, raw_fields: str) -> dict:
    parts = raw_fields.split("~")
    if len(parts) < 39:
        return {"symbol": symbol, "raw_fields": parts}

    def to_float(val: str):
        try:
            return float(val) if val != "" else None
        except ValueError:
            return val

    return {
        "symbol": symbol,
        "name": parts[1],
        "code": parts[2],
        "price": to_float(parts[3]),
        "prev_close": to_float(parts[4]),
        "open": to_float(parts[5]),
        "volume_lots": to_float(parts[6]),
        "change": to_float(parts[31]),
        "change_pct": to_float(parts[32]),
        "high": to_float(parts[33]),
        "low": to_float(parts[34]),
        "amount_10k": to_float(parts[37]) if len(parts) > 37 else None,
        "turnover_rate": to_float(parts[38]) if len(parts) > 38 else None,
        "timestamp": parts[30],  # YYYYMMDDHHMMSS 字符串，不是 Unix 时间戳
    }


async def fetch_from_tencent(symbols: list[str]) -> dict[str, dict]:
    url = TENCENT_QUOTE_URL + ",".join(symbols)
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://gu.qq.com/",
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"请求腾讯行情接口失败: {exc}")

    # 腾讯返回 GBK，必须显式解码，否则中文名称乱码
    text = resp.content.decode("gbk", errors="replace")
    return {sym: parse_tencent_line(sym, raw) for sym, raw in PATTERN.findall(text)}


@app.get("/health")
def health():
    return {"status": "ok", "cache_ttl_seconds": CACHE_TTL_SECONDS}


@app.get("/quotes")
async def get_quotes(
    symbols: str = Query(
        ...,
        description="逗号分隔的证券代码，支持 sh600519 / 600519 / 600519.SH 等写法",
        examples=["sh600519,sz000858"],
    )
):
    raw_symbols = [s.strip() for s in symbols.split(",") if s.strip()]
    if not raw_symbols:
        raise HTTPException(status_code=400, detail="symbols 不能为空")

    # 去重（按规范化后的 key），同时保留原始输入顺序和原始写法
    seen: set[str] = set()
    pairs: list[tuple[str, str]] = []  # [(raw, normalized), ...]
    for raw in raw_symbols:
        norm = _normalize_code(raw)
        if norm in seen:
            continue
        seen.add(norm)
        pairs.append((raw, norm))

    now = time.monotonic()
    result_map: dict[str, dict] = {}
    missing_symbols: list[str] = []
    cache_hits = 0

    # 第一段锁：只做缓存检查与过期清理，不做任何网络等待
    async with _cache_lock:
        expired_keys = [k for k, (exp, _) in _quote_cache.items() if exp <= now]
        for k in expired_keys:
            del _quote_cache[k]

        for _, norm in pairs:
            cached = _quote_cache.get(norm)
            if cached and cached[0] > now:
                result_map[norm] = cached[1]
                cache_hits += 1
            else:
                missing_symbols.append(norm)

    # 网络请求放在锁外，避免缓存未命中时把所有并发请求串行化
    # 代价：极端并发下同一个 symbol 可能被重复拉取一次，对个人工具影响可忽略
    if missing_symbols:
        fetched = await fetch_from_tencent(missing_symbols)
        expire_at = time.monotonic() + CACHE_TTL_SECONDS

        # 第二段锁：只写缓存
        async with _cache_lock:
            for norm in missing_symbols:
                item = fetched.get(norm, {"symbol": norm, "error": "未找到数据"})
                _quote_cache[norm] = (expire_at, item)
                result_map[norm] = item

    # 按调用方原始输入顺序输出，并附上 requested 字段方便对应
    items: list[dict] = []
    for raw, norm in pairs:
        item = dict(result_map.get(norm, {"symbol": norm, "error": "未找到数据"}))
        item["requested"] = raw
        items.append(item)

    return {
        "count": len(items),
        "cache_hits": cache_hits,
        "cache_misses": len(missing_symbols),
        "ttl_seconds": CACHE_TTL_SECONDS,
        "data": items,
    }


def _parse_kline_rows(symbol: str, payload: dict, period: str) -> list[dict]:
    """解析腾讯 fqkline 返回的K线行。

    腾讯按 qfq{period}（前复权，个股）或 {period}（指数无复权数据）下发，
    行格式为 [日期, 开, 收, 高, 低, 量(手)]，个别市场多一列成交额。
    """
    payload_data = payload.get("data") if isinstance(payload, dict) else None
    node = payload_data.get(symbol) if isinstance(payload_data, dict) else None
    if not isinstance(node, dict):
        return []

    rows = None
    for key in (f"qfq{period}", period):
        candidate = node.get(key)
        if isinstance(candidate, list) and candidate:
            rows = candidate
            break
    if rows is None:
        return []

    out: list[dict] = []
    for row in rows:
        try:
            if isinstance(row, dict):
                date = str(row.get("date", ""))
                open_price = float(row["open"])
                close_price = float(row["close"])
                high_price = float(row["high"])
                low_price = float(row["low"])
                volume_lots = float(row["volume"])
                amount = float(row["amount"]) if row.get("amount") not in (None, "") else None
            elif isinstance(row, (list, tuple)) and len(row) >= 6:
                date = str(row[0])
                open_price = float(row[1])
                close_price = float(row[2])
                high_price = float(row[3])
                low_price = float(row[4])
                volume_lots = float(row[5])
                amount = float(row[6]) if len(row) > 6 and row[6] not in (None, "") else None
            else:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        if not date:
            continue
        out.append({
            "date": date,
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "close": close_price,
            "volume_lots": volume_lots,
            "amount": amount,
        })

    out.sort(key=lambda r: r["date"])
    return out


@app.get("/kline")
async def get_kline(
    symbol: str = Query(
        ...,
        description="证券代码，支持 sh600519 / 600519 / 600519.SH 等写法",
        examples=["sh600519"],
    ),
    period: str = Query("day", description="K线周期：day / week / month"),
    count: int = Query(320, ge=1, le=640, description="返回最近的K线数量，最多640"),
):
    # 手工校验避免不同 FastAPI/Pydantic 版本 pattern/regex 参数差异
    if period not in ("day", "week", "month"):
        raise HTTPException(status_code=400, detail="period 仅支持 day / week / month")

    norm = _normalize_code(symbol)
    cache_key = f"{norm}:{period}:{count}"
    now = time.monotonic()

    # 第一段锁：只做缓存检查与过期清理，不做任何网络等待
    async with _kline_lock:
        expired_keys = [k for k, (exp, _) in _kline_cache.items() if exp <= now]
        for k in expired_keys:
            del _kline_cache[k]

        cached = _kline_cache.get(cache_key)
        if cached and cached[0] > now:
            return {
                "symbol": norm,
                "period": period,
                "count": len(cached[1]),
                "cache": "hit",
                "ttl_seconds": KLINE_CACHE_TTL_SECONDS,
                "data": cached[1],
            }

    # 腾讯 fqkline：param=代码,周期,,,数量,前复权；指数无前复权数据，解析时自动回退 {period} 键
    url = f"{TENCENT_KLINE_URL}?param={norm},{period},,,{count},qfq"
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://gu.qq.com/",
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"请求腾讯K线接口失败: {exc}")

    try:
        payload = resp.json()
    except ValueError:
        raise HTTPException(status_code=502, detail="腾讯K线接口返回非JSON数据")

    rows = _parse_kline_rows(norm, payload, period)
    if not rows:
        raise HTTPException(status_code=404, detail=f"未获取到 {norm} 的 {period} K线数据")

    # 只保留最近 count 根，保证契约
    rows = rows[-count:]
    expire_at = time.monotonic() + KLINE_CACHE_TTL_SECONDS

    # 第二段锁：只写缓存
    async with _kline_lock:
        _kline_cache[cache_key] = (expire_at, rows)

    return {
        "symbol": norm,
        "period": period,
        "count": len(rows),
        "cache": "miss",
        "ttl_seconds": KLINE_CACHE_TTL_SECONDS,
        "data": rows,
    }


def _clean_stock_name(name: str) -> str:
    """去掉东财名称中的半角/全角空格："盐 田 港" -> "盐田港"。"""
    return name.replace(" ", "").replace("\u3000", "")


def _stock_suffix(code: str, market) -> str:
    """东财 f13 市场：1=上交所 -> .SH；0 且 43/83/87/92 开头为北交所 -> .BJ；其余 -> .SZ。"""
    if market == 1:
        return ".SH"
    if code[:1] in ("4", "8", "9"):
        return ".BJ"
    return ".SZ"


async def _fetch_list_page(client: httpx.AsyncClient, page: int) -> dict:
    resp = await client.get(
        EASTMONEY_LIST_URL,
        params={
            "pn": page,
            "pz": STOCKS_PAGE_SIZE,
            "po": 1,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": "f12",
            "fs": STOCKS_FS,
            "fields": "f12,f13,f14",
        },
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://quote.eastmoney.com/",
        },
    )
    resp.raise_for_status()
    return resp.json()


@app.get("/stocks")
async def get_stocks():
    global _stocks_cache
    now = time.monotonic()

    # 第一段锁：只读缓存，不做网络等待
    async with _stocks_lock:
        if _stocks_cache is not None and _stocks_cache[0] > now:
            return {
                "count": len(_stocks_cache[1]),
                "cache": "hit",
                "ttl_seconds": STOCKS_CACHE_TTL_SECONDS,
                "data": _stocks_cache[1],
            }

    rows: list[dict] = []
    seen: set[str] = set()

    def _absorb(diff) -> None:
        if not isinstance(diff, list):
            return
        for row in diff:
            if not isinstance(row, dict):
                continue
            code = row.get("f12")
            name = row.get("f14")
            market = row.get("f13")
            if not isinstance(code, str) or not code or not isinstance(name, str) or not name:
                continue
            full = code + _stock_suffix(code, market)
            if full in seen:
                continue
            seen.add(full)
            rows.append({"code": full, "name": _clean_stock_name(name)})

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            first = await _fetch_list_page(client, 1)
            node = first.get("data")
            if not isinstance(node, dict):
                raise HTTPException(status_code=502, detail="东财清单接口返回异常")
            total = node.get("total")
            if not isinstance(total, int) or total <= 0:
                raise HTTPException(status_code=502, detail="东财清单接口未返回总数")

            _absorb(node.get("diff"))
            pages = (total + STOCKS_PAGE_SIZE - 1) // STOCKS_PAGE_SIZE
            semaphore = asyncio.Semaphore(STOCKS_CONCURRENCY)

            async def _fetch_and_absorb(page: int) -> None:
                async with semaphore:
                    payload = await _fetch_list_page(client, page)
                    data = payload.get("data")
                    if isinstance(data, dict):
                        _absorb(data.get("diff"))

            await asyncio.gather(*(_fetch_and_absorb(p) for p in range(2, pages + 1)))
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"请求东财清单接口失败: {exc}")
    except ValueError:
        raise HTTPException(status_code=502, detail="东财清单接口返回非JSON数据")

    # 健全性校验：沪深A股约5500+，加北交所约5900；异常偏小说明上游接口变更
    if len(rows) <= 4000:
        raise HTTPException(status_code=502, detail=f"股票清单数量异常: {len(rows)}")

    rows.sort(key=lambda r: r["code"])
    _stocks_cache = (time.monotonic() + STOCKS_CACHE_TTL_SECONDS, rows)

    return {
        "count": len(rows),
        "cache": "miss",
        "ttl_seconds": STOCKS_CACHE_TTL_SECONDS,
        "data": rows,
    }
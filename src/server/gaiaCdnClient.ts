import readline from 'node:readline';
import { Readable } from 'node:stream';
import type { ReadableStream as NodeWebReadableStream } from 'node:stream/web';
import zlib from 'node:zlib';

const ALLOWED_CDN_HOSTS = new Set(['cdn.gea.esac.esa.int', 'gaia-dr4.eu-1.cdn77-storage.com']);
const CDN_DATA_BASE = 'https://cdn.gea.esac.esa.int';
const CDN_INDEX_BASE = 'https://gaia-dr4.eu-1.cdn77-storage.com';

export type CdnProductType = 'EPOCH_PHOTOMETRY' | 'XP_SAMPLED' | 'RVS';

interface ProductSpec {
  prefix: string;
  filePrefix: string;
}

const PRODUCT_SPECS: Record<CdnProductType, ProductSpec> = {
  EPOCH_PHOTOMETRY: {
    prefix: 'Gaia/gdr3/Photometry/epoch_photometry/',
    filePrefix: 'EpochPhotometry_',
  },
  XP_SAMPLED: {
    prefix: 'Gaia/gdr3/Spectroscopy/xp_sampled_mean_spectrum/',
    filePrefix: 'XpSampledMeanSpectrum_',
  },
  RVS: {
    prefix: 'Gaia/gdr3/Spectroscopy/rvs_mean_spectrum/',
    filePrefix: 'RvsMeanSpectrum_',
  },
};

interface ShardEntry {
  minHp8: number;
  maxHp8: number;
  key: string;
}

const shardCache = new Map<CdnProductType, Map<string, ShardEntry>>();

function assertAllowedCdnUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:' || !ALLOWED_CDN_HOSTS.has(parsed.hostname)) {
    throw new Error(`Blocked request to non-allowlisted CDN host: ${parsed.hostname}`);
  }
  return parsed;
}

export function sourceIdToHealpix8(sourceId: string): number {
  return Number(BigInt(sourceId) >> 43n);
}

function getCacheMap(product: CdnProductType): Map<string, ShardEntry> {
  let map = shardCache.get(product);
  if (!map) {
    map = new Map<string, ShardEntry>();
    shardCache.set(product, map);
  }
  return map;
}

function findInCache(product: CdnProductType, hp8: number): ShardEntry | null {
  const map = getCacheMap(product);
  for (const entry of map.values()) {
    if (hp8 >= entry.minHp8 && hp8 <= entry.maxHp8) {
      return entry;
    }
  }
  return null;
}

function parseShardKey(key: string): ShardEntry | null {
  const m = key.match(/_(\d{6})-(\d{6})\.csv\.gz$/);
  if (!m) return null;
  return {
    minHp8: Number(m[1]),
    maxHp8: Number(m[2]),
    key,
  };
}

async function fetchShardWindow(product: CdnProductType, startHp8: number): Promise<ShardEntry[]> {
  const spec = PRODUCT_SPECS[product];
  const padded = String(Math.max(0, startHp8)).padStart(6, '0');
  const params = new URLSearchParams({
    'list-type': '2',
    prefix: spec.prefix,
    'start-after': `${spec.prefix}${spec.filePrefix}${padded}`,
    'max-keys': '180',
  });
  const url = `${CDN_INDEX_BASE}/?${params.toString()}`;
  assertAllowedCdnUrl(url);

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 15000);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: ctrl.signal,
      headers: { 'User-Agent': 'GaiaSentinel/1.2 (Astronomical Research Client)' },
    });
    clearTimeout(timer);
    if (!resp.ok) {
      throw new Error(`ESA CDN index HTTP ${resp.status}`);
    }
    const xml = await resp.text();
    const cache = getCacheMap(product);
    const entries: ShardEntry[] = [];
    for (const match of xml.matchAll(/<Key>([^<]+\.csv\.gz)<\/Key>/g)) {
      const parsed = parseShardKey(match[1]);
      if (parsed) {
        cache.set(parsed.key, parsed);
        entries.push(parsed);
      }
    }
    return entries;
  } catch (err) {
    clearTimeout(timer);
    throw err;
  }
}

export async function resolveCdnShardKey(
  product: CdnProductType,
  sourceId: string
): Promise<string | null> {
  const hp8 = sourceIdToHealpix8(sourceId);
  const cached = findInCache(product, hp8);
  if (cached) return cached.key;

  // Step backward from hp8 to catch the shard whose lower bound precedes hp8
  for (const lookback of [4000, 15000, 45000]) {
    const startHp = Math.max(0, hp8 - lookback);
    await fetchShardWindow(product, startHp);
    const hit = findInCache(product, hp8);
    if (hit) return hit.key;
    if (startHp === 0) break;
  }
  return null;
}

// Fast RFC-4180 CSV line splitter respecting quoted Gaia array cells like "[1.2, 3.4]"
function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

function extractLeadingSourceId(line: string, sourceIdColIndex: number): string | null {
  // Fast zero-allocation scan for the source_id column (column 0 for XP/RVS, column 1 for EpochPhotometry)
  if (sourceIdColIndex === 0) {
    const comma = line.indexOf(',');
    return comma > 0 ? line.slice(0, comma).trim() : null;
  }
  if (sourceIdColIndex === 1) {
    const c1 = line.indexOf(',');
    if (c1 < 0) return null;
    const c2 = line.indexOf(',', c1 + 1);
    return c2 > c1 ? line.slice(c1 + 1, c2).trim() : null;
  }
  const parts = splitCsvLine(line);
  return parts[sourceIdColIndex] ?? null;
}

export interface CdnShardScanResult {
  rowsById: Map<string, Array<Record<string, string>>>;
  shardUrls: string[];
  errors: string[];
}

async function scanSingleCdnShard(
  shardKey: string,
  wantedIds: Set<string>,
  timeoutMs = 30_000
): Promise<Map<string, Record<string, string>>> {
  const url = `${CDN_DATA_BASE}/${shardKey}`;
  assertAllowedCdnUrl(url);

  const matched = new Map<string, Record<string, string>>();
  let maxWantedBigInt = 0n;
  for (const id of wantedIds) {
    const bi = BigInt(id);
    if (bi > maxWantedBigInt) maxWantedBigInt = bi;
  }

  const ctrl = new AbortController();
  let stoppedIntentionally = false;
  let webReadable: Readable | null = null;
  let gunzip: zlib.Gunzip | null = null;
  let rl: readline.Interface | null = null;

  const forceClose = (intentional: boolean) => {
    if (intentional) stoppedIntentionally = true;
    try {
      rl?.close();
    } catch {
      // ignore close errors
    }
    try {
      gunzip?.destroy();
    } catch {
      // ignore destroy errors
    }
    try {
      webReadable?.destroy();
    } catch {
      // ignore destroy errors
    }
    try {
      ctrl.abort();
    } catch {
      // ignore abort errors
    }
  };

  // Hard total-shard timeout AND 12-second stall watchdog so a hung TCP/gzip stream can NEVER deadlock
  let timedOut = false;
  const hardTimer = setTimeout(() => {
    timedOut = true;
    forceClose(false);
  }, timeoutMs);

  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  const resetIdleTimer = () => {
    if (idleTimer) clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      timedOut = true;
      forceClose(false);
    }, 12_000);
  };

  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: ctrl.signal,
      headers: { 'User-Agent': 'GaiaSentinel/1.2 (Astronomical Research Client)' },
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`ESA CDN HTTP ${resp.status} for ${shardKey}`);
    }

    webReadable = Readable.fromWeb(resp.body as unknown as NodeWebReadableStream);
    gunzip = zlib.createGunzip();

    // CRITICAL: When either upstream or gunzip errors/aborts, force-close readline & peer streams
    // immediately so `for await (const rawLine of rl)` NEVER deadlocks waiting for EOF.
    const onStreamError = () => {
      forceClose(stoppedIntentionally);
    };
    webReadable.on('error', onStreamError);
    gunzip.on('error', onStreamError);
    webReadable.on('close', () => {
      if (timedOut || stoppedIntentionally) {
        try {
          gunzip?.destroy();
          rl?.close();
        } catch {
          // ignore
        }
      }
    });

    const piped = webReadable.pipe(gunzip);
    rl = readline.createInterface({ input: piped, crlfDelay: Infinity });
    rl.on('error', () => {});

    resetIdleTimer();
    let headers: string[] | null = null;
    let sourceIdCol = 0;

    try {
      for await (const rawLine of rl) {
        resetIdleTimer();
        if (!rawLine || rawLine[0] === '#') continue;
        if (!headers) {
          headers = splitCsvLine(rawLine).map((h) => h.toLowerCase());
          const idx = headers.indexOf('source_id');
          sourceIdCol = idx >= 0 ? idx : 0;
          continue;
        }

        const rowId = extractLeadingSourceId(rawLine, sourceIdCol);
        if (!rowId) continue;

        if (wantedIds.has(rowId)) {
          const parts = splitCsvLine(rawLine);
          if (parts.length >= headers.length) {
            const obj: Record<string, string> = {};
            for (let c = 0; c < headers.length; c++) {
              obj[headers[c]] = parts[c] ?? '';
            }
            matched.set(rowId, obj);
          }
          if (matched.size >= wantedIds.size) {
            forceClose(true);
            break;
          }
        } else if (/^\d{8,20}$/.test(rowId)) {
          // Gaia bulk shards are ordered by source_id ascending — stop early once past all wanted IDs
          if (BigInt(rowId) > maxWantedBigInt) {
            forceClose(true);
            break;
          }
        }
      }
    } catch (streamErr) {
      if (!stoppedIntentionally && !timedOut) {
        throw streamErr;
      }
    }

    if (timedOut && matched.size === 0) {
      throw new Error(`CDN shard ${shardKey} timed out after ${Math.round(timeoutMs / 1000)}s`);
    }
    return matched;
  } catch (err) {
    if (stoppedIntentionally || (timedOut && matched.size > 0)) return matched;
    throw err;
  } finally {
    clearTimeout(hardTimer);
    if (idleTimer) clearTimeout(idleTimer);
    try {
      rl?.close();
    } catch {
      // ignore
    }
    try {
      gunzip?.destroy();
    } catch {
      // ignore
    }
    try {
      webReadable?.destroy();
    } catch {
      // ignore
    }
  }
}

export interface CdnProgressInfo {
  product: CdnProductType;
  completedShards: number;
  totalShards: number;
  matchedStars: number;
  totalStars: number;
}

/**
 * Fetches Gaia DR3 EPOCH_PHOTOMETRY, XP_SAMPLED, or RVS rows directly from ESA's static
 * CDN77 bulk archive (`cdn.gea.esac.esa.int`), grouping stars by HEALPix8 shard and
 * aborting each gzip stream as soon as all requested stars are found.
 */
export async function fetchProductsFromEsaCdn(
  product: CdnProductType,
  sourceIds: string[],
  onProgress?: (info: CdnProgressInfo) => void
): Promise<CdnShardScanResult> {
  const rowsById = new Map<string, Array<Record<string, string>>>();
  const shardUrls: string[] = [];
  const errors: string[] = [];

  if (sourceIds.length === 0) {
    return { rowsById, shardUrls, errors };
  }

  // Sort by HEALPix8 ascending before resolving shard keys so each 180-key S3 XML window
  // hits cache for all neighboring stars (avoids dozens of redundant S3 index calls).
  const sortedIds = [...new Set(sourceIds)].sort(
    (a, b) => sourceIdToHealpix8(a) - sourceIdToHealpix8(b)
  );

  // Group all requested sourceIds by their exact HEALPix8 shard
  const shardGroups = new Map<string, Set<string>>();
  for (const id of sortedIds) {
    try {
      const shardKey = await resolveCdnShardKey(product, id);
      if (!shardKey) continue;
      let group = shardGroups.get(shardKey);
      if (!group) {
        group = new Set<string>();
        shardGroups.set(shardKey, group);
      }
      group.add(id);
    } catch (err) {
      errors.push(`Shard lookup failed for ${id}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  // Scan up to 6 static CDN77 shards in parallel for fast bulk harvesting
  const entries = Array.from(shardGroups.entries());
  const totalShards = entries.length;
  let completedShards = 0;
  onProgress?.({
    product,
    completedShards: 0,
    totalShards,
    matchedStars: 0,
    totalStars: sortedIds.length,
  });

  const concurrency = 6;
  let cursor = 0;

  const worker = async () => {
    while (cursor < entries.length) {
      const myIdx = cursor++;
      const [shardKey, wantedIds] = entries[myIdx];
      shardUrls.push(`${CDN_DATA_BASE}/${shardKey}`);
      try {
        const matched = await scanSingleCdnShard(shardKey, wantedIds);
        for (const [id, row] of matched.entries()) {
          rowsById.set(id, [row]);
        }
      } catch (err) {
        errors.push(`CDN shard ${shardKey}: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        completedShards++;
        onProgress?.({
          product,
          completedShards,
          totalShards,
          matchedStars: rowsById.size,
          totalStars: sortedIds.length,
        });
      }
    }
  };

  await Promise.all(
    Array.from({ length: Math.min(concurrency, Math.max(1, entries.length)) }, () => worker())
  );

  return { rowsById, shardUrls, errors };
}

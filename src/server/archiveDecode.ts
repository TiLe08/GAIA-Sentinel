import zlib from 'node:zlib';

// The ESA Gaia DataLink server can answer with a plain file, a gzip stream, or a ZIP
// bundle (it always zips when several files are returned, and may zip a single file too).
// The old code skipped any zipped answer, which silently threw the data away.
// These helpers turn any of those answers back into the text of the CSV file inside.

function readU16(buf: Buffer, off: number): number {
  return buf.readUInt16LE(off);
}

function readU32(buf: Buffer, off: number): number {
  return buf.readUInt32LE(off);
}

export function isZip(buf: Buffer): boolean {
  return buf.length >= 4 && buf[0] === 0x50 && buf[1] === 0x4b && buf[2] === 0x03 && buf[3] === 0x04;
}

export function isGzip(buf: Buffer): boolean {
  return buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b;
}

/** Returns every file in a ZIP archive as { name, data }. Supports stored and deflated entries. */
export function unzipEntries(buf: Buffer): Array<{ name: string; data: Buffer }> {
  // Find the End Of Central Directory record (it sits in the last 64 KB + 22 bytes)
  const minEocd = Math.max(0, buf.length - 0xffff - 22);
  let eocd = -1;
  for (let i = buf.length - 22; i >= minEocd; i--) {
    if (readU32(buf, i) === 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error('ZIP archive is missing its central directory');

  const entryCount = readU16(buf, eocd + 10);
  let ptr = readU32(buf, eocd + 16);
  const entries: Array<{ name: string; data: Buffer }> = [];

  for (let e = 0; e < entryCount; e++) {
    if (readU32(buf, ptr) !== 0x02014b50) throw new Error('Corrupt ZIP central directory');
    const method = readU16(buf, ptr + 10);
    const compSize = readU32(buf, ptr + 20);
    const nameLen = readU16(buf, ptr + 28);
    const extraLen = readU16(buf, ptr + 30);
    const commentLen = readU16(buf, ptr + 32);
    const localOffset = readU32(buf, ptr + 42);
    const name = buf.subarray(ptr + 46, ptr + 46 + nameLen).toString('utf8');
    ptr += 46 + nameLen + extraLen + commentLen;

    if (readU32(buf, localOffset) !== 0x04034b50) throw new Error('Corrupt ZIP local header');
    const localNameLen = readU16(buf, localOffset + 26);
    const localExtraLen = readU16(buf, localOffset + 28);
    const dataStart = localOffset + 30 + localNameLen + localExtraLen;
    const raw = buf.subarray(dataStart, dataStart + compSize);

    if (name.endsWith('/')) continue; // directory entry
    let data: Buffer;
    if (method === 0) data = Buffer.from(raw);
    else if (method === 8) data = zlib.inflateRawSync(raw);
    else throw new Error(`Unsupported ZIP compression method ${method}`);
    entries.push({ name, data });
  }
  return entries;
}

/**
 * Decode a DataLink response body into text. For a ZIP bundle, returns the entry whose
 * name starts with `preferNamePrefix` (e.g. "EPOCH_PHOTOMETRY"), else the first .csv entry.
 */
export function decodeDataLinkBody(buf: Buffer, preferNamePrefix?: string): string {
  if (isGzip(buf)) {
    return decodeDataLinkBody(zlib.gunzipSync(buf), preferNamePrefix);
  }
  if (isZip(buf)) {
    const entries = unzipEntries(buf);
    const prefix = preferNamePrefix?.toLowerCase();
    const pick =
      (prefix ? entries.find((en) => en.name.toLowerCase().startsWith(prefix)) : undefined) ??
      entries.find((en) => en.name.toLowerCase().endsWith('.csv')) ??
      entries[0];
    if (!pick) return '';
    return decodeDataLinkBody(pick.data);
  }
  return buf.toString('utf8');
}

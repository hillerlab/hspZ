export const BASE = "/hspZ/"
export const DOC_VERSION = process.env.HSPZ_DOC_VERSION || "v0.2.0"
// The release commit of v0.2.0, which these pages describe.
export const SOURCE_COMMIT = "d0a5ce5780b7250bccd1f2700a3b33897132ad83"

export function withBase(path = "") {
  return `${BASE}${path.replace(/^\/+/, "")}`
}

export function sourceUrl(source: string) {
  const path = source.split("::", 1)[0]
  return `https://github.com/hillerlab/hspZ/blob/${DOC_VERSION}/${path}`
}

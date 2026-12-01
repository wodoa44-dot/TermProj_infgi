# Official animal-data integration

Checked on **2026-12-01** against the official public-data portal and its embedded Swagger 2.0 specifications. This is documentation verification plus an **unauthenticated rejection probe**, not a successful authenticated data integration test. No API key was supplied during development, and no live rescue/loss announcements are bundled or fabricated.

## Official services and access

| Search direction | Official service | Endpoint | Date parameters |
|---|---|---|---|
| Owner photo to rescued animals | [Rescued-animal service 15098931](https://www.data.go.kr/data/15098931/openapi.do) | `https://apis.data.go.kr/1543061/abandonmentPublicService_v2/abandonmentPublic_v2` | `bgnde`, **`endde`** |
| Finder photo to lost animals | [Lost-animal service 15141910](https://www.data.go.kr/data/15141910/openapi.do) | `https://apis.data.go.kr/1543061/lossInfoService/lossInfo` | `bgnde`, **`ended`** |

Both official pages identify the Animal and Plant Quarantine Agency as provider, show modification date **2026-01-23**, label access as free with **unrestricted use**, and require the public-data portal `serviceKey`. The current portal describes development/production applications as automatic approval. This does not mean an arbitrary unauthenticated request is authorized, and quotas depend on the approved account. Check the current portal before production use.

Apply for **both** services at their linked official pages. On the inference server set `APMS_SERVICE_KEY`, or set `APMS_RESCUE_SERVICE_KEY` and `APMS_LOSS_SERVICE_KEY` separately when your approvals/keys differ. Use an environment variable or the ignored local `.env` mechanism documented by the application; never put a key into HTML, browser storage, a public URL, screenshot, or Git. The adapter accepts a raw or percent-encoded portal key and encodes it once. No key is required to view the supplied research samples.

The actual no-key requests returned **HTTP 401**, gateway code `20`, `SERVICE_KEY_IS_NULL` for both services. [Recorded rejection evidence](api_sources/unauthenticated_probe.json) contains no credential and no animal records.

## Confirmed response fields and limits

The full official specifications extracted from each portal page are retained as [rescue Swagger](api_sources/rescue_official_swagger.json) and [loss Swagger](api_sources/loss_official_swagger.json). These are original documentation contracts, not captured successful API payloads. [Extraction provenance](api_sources/provenance.json) records source URLs and SHA-256 digests.

| Meaning | Rescue v2 field | Loss field | Application treatment |
|---|---|---|---|
| Animal photo | `popfile1` through `popfile8` | `popfile` | Preserve actual supplied URLs; cache only verified official-host image bytes. Missing images stay missing. |
| Receipt date | `happenDt` | `happenDt` | Label **Receipt date**. The official description is not an exact finding/loss time. |
| Location | `happenPlace` | `happenAddr`, `happenAddrDtl`, `happenPlace` (nearby building) | Display only supplied fields. |
| Breed/color/sex/age | `kindCd`, `kindFullNm`, `kindNm`, `colorCd`, `sexCd`, `age` | `kindCd`, `colorCd`, `sexCd`, `age` | No inferred identity facts. |
| Shelter and public contact | `careNm`, `careTel`, `careAddr` | Not supplied | Public shelter contact only. |
| Notice/status | `noticeNo`, `desertionNo`, `noticeSdt`, `noticeEdt`, `processState` | No documented stable notice identifier | Loss records get an application fingerprint, explicitly not an official notice number. |
| Personal contact | Not needed | `callName`, `callTel`, `rfidCd` | Excluded from normalized output and disk cache. A flag indicates that a contact exists on the official portal. |
| Features/jurisdiction | `specialMark`, `orgNm` | `specialMark`, `orgNm` | Public API text only; source may still contain identifying text/images and needs review. |
| Original detail URL | Not in the official schema | Not in the official schema | `original_notice_url` remains null. Link to the official portal for lookup; never present a guessed URL as a verified source announcement. |

Do not confuse old API examples using `popfile` with rescue **v2**. Do not fabricate a finding time from the receipt date. The loss endpoint's documented end-date spelling **`ended`** is intentional.

## Runtime, indexing and privacy

`dog_backend.public_api.PublicAnimalClient.query()` fetches only the requested date range and region/district/breed codes, always with `upkind=417000` for dogs. At most ten pages and at most 1,000 records per page are permitted; defaults are three pages of 100. The response reports fetched pages, total count, `has_more`, query filters and UTC fetch timestamp so the UI can disclose partial coverage.

Normalized metadata is cached for one hour in the ignored `dog_backend/.cache/public_animals/` folder. Cached results keep their original timestamp and set `cache_hit=true`; failed refreshes never silently substitute an empty or fabricated gallery. There is no raw response cache, reporter-name/RFID field, or API key in the normalized cache. The photo downloader allows only `animal.go.kr` and subdomains, validates every redirect, limits downloads to 12 MiB/30 megapixels, strips EXIF by re-encoding and refreshes its image cache after 24 hours. A previously unseen host fails with a specific message pending verification. `prune_cache()` removes adapter-owned files older than seven days. A production operator must schedule it or invoke it during indexing, apply a storage quota, and remove resolved/withdrawn records on refresh.

The adapter's `status()` reports whether a key is configured; this **does not establish live validation**. Only a successful request can set `authenticated_request_succeeded=true`. Successful metadata retrieval alone does not establish image download, dog detection or matching accuracy. Search and detection must report their own actual outcomes. Mock tests are explicitly named and contain `MOCK` identifiers; they are never shipped as source announcements.

## Legal alternatives without an API key

1. **DogFaceNet research images** are the verified no-key real-data path already used by this repository, from the [author's Zenodo record](https://zenodo.org/records/12578449), with attribution under that record's CC BY 4.0 declaration. They support identity-retrieval evaluation, **not current missing/structure animal records**, shelter contacts or geographical filtering.
2. The [official animal-protection portal](https://www.animal.go.kr/) offers human-facing announcements. The API documentation does not grant a separate unlimited scraping contract or guarantee detail-link stability. This implementation links visitors to the official site and does not bypass authentication or scrape personal loss reports. A user can provide a lawfully exported response or their own reviewed records; their provenance and freshness must remain visible.
3. Public-data portal file datasets and municipal open-data services may offer historical structured information, but no nationwide no-key photo-bearing rescue-and-loss feed with verified current license/coverage was established in this run. They are therefore **not substituted silently**. Obtain the official API approval for the intended live national search.

## Reproduce the contract checks

```bash
python -m unittest tests.test_public_api -v
```

Tests cover current official field names, differing date parameters, JSON/XML/singleton/empty shapes, recorded real no-key gateway rejection, bounded pagination, cache behavior, percent-encoded keys, key-redacted errors, missing-key refusal, metadata privacy and rejected proxy hosts. They require no network and use synthetic records only. Authenticated API/image end-to-end checks remain pending until an approved key is configured.

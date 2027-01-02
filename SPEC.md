# Service-Owned Transcript Semantics Spec

§G
G1: Make ASR service sole owner of transcription semantics: vocabulary biasing, cleanup, filler handling, correction, and optional translation.
G2: Return final semantic transcript from audio endpoint so thin clients only present/insert received text.
G3: Select Whisper, optional Qwen3-ASR, or optional Parakeet Ultra per request through existing OpenAI-compatible `model` field; requests without explicit engine use configured default engine.
G4: Advertise currently enabled transcription models to clients without exposing the cleanup LLM as an ASR choice.

§C
C1: Keep `POST /v1/audio/transcriptions` OpenAI-compatible for existing clients.
C2: No client-specific vocabulary, fuzzy threshold, filler filter, or post-processing model required in desktop client.
C3: Cleanup remains conservative, meaning-preserving, language-preserving unless translation explicitly requested.
C4: Post-processing remains optional; disabled/unavailable optional cleanup fails open to raw Whisper text unless request selects required behavior.
C5: Vocabulary context is bounded, sanitized, excluded from logs, and must not silently become permanent server state.
C6: Translation never occurs implicitly. Request must select translation and target semantics explicitly.
C7: Tests require no GPU, network, live Whisper, or live LLM.
C8: `whisper-1` continues to select Whisper; optional engines run only when enabled; requests without explicit engine use configured default (Parakeet Ultra when enabled, else Whisper).

§I
I.transcribe: `POST /v1/audio/transcriptions` accepts multipart audio, `model`, `temperature`, optional `language`, optional bounded `prompt`; returns final text after configured service processing.
I.translate: Add explicit translation API contract before enabling client controls: OpenAI-compatible `POST /v1/audio/translations` for English, with separately documented/versioned extension if arbitrary target languages are supported.
I.postprocess: `POST /v1/text/postprocess` and `POST /v1/chat/completions` expose service cleanup directly; audio endpoint may invoke same internal pipeline.
I.config: Optional `ASR_POSTPROCESS_PROMPT_FILE` loads UTF-8 cleanup instructions at startup; per-request instruction takes precedence, unset retains built-in instructions. `ASR_POSTPROCESS_*` owns provider/model/token/timeout/prompt/failure policy; clients never receive these secrets.
I.models: `model=whisper-1` selects Whisper; `model=qwen3-asr-1.7b` selects resident Qwen3-ASR when `ASR_QWEN_ENABLED=1`; missing, empty or other model values select default engine. `ASR_QWEN_*` configures checkpoint, interpreter, and GPU placement.
I.default: `ASR_DEFAULT_ENGINE=auto|whisper|parakeet|qwen` selects engine for requests without explicit selector; `auto` (default) = Parakeet when enabled, else Whisper. `GET /health` reports `default_model` catalog ID.
I.catalog: Authenticated `GET /v1/audio/models` lists transcription model IDs in OpenAI list format; `GET /v1/models` keeps its broader compatibility catalog.
I.history: Optional `ASR_AUDIO_HISTORY_*` settings enable local diagnostic records; successful archived audio responses add `request_id`, failed archived requests return `X-Request-ID`. No HTTP archive access.
I.parakeet: `model=parakeet-ultra` selects isolated worker only when `ASR_PARAKEET_ENABLED=1`; `ASR_PARAKEET_BACKEND=photon|cpp` selects Photon or local C-API library + GGUF. Other `ASR_PARAKEET_*` settings configure ID, interpreter, GPU, cache, residency, and optional local cleanup GPU handoff. Language detection automatic; vocabulary hints and temperature ignored.
I.residency: `ASR_SINGLE_RESIDENT_MODEL=1` serializes ASR inference and unloads other ASR engines before the selected engine runs; enable keep-warm on persistent engines. Cleanup residency independent.

I.gpu-health: `GET /health/gpu` exposes cached NVIDIA driver readiness (200 ok/skipped, 503 checking/unavailable with sanitized reason). `GET /health` retains liveness. Optional `ASR_GPU_HEALTH_ENABLED=0|1` overrides automatic detection.

I.healthchecks: Optional independent systemd user timer calls `GET /health/gpu` every minute and posts sanitized status to the configured Healthchecks.io UUID ping URL or `/fail`; unreachable/starting withholds heartbeat. Private URL configured outside repo.

§V
V1: Audio processing order is fixed and tested: validate request → transcribe with optional `language`/`prompt` context → optional conservative cleanup → optional explicitly requested translation → response.
V2: Without explicit translation request, output language remains source language and cleanup never translates.
V3: `prompt` vocabulary/context reaches Whisper `initial_prompt`, is capped, is never logged verbatim, and does not persist across requests.
V4: No generic edit-distance/fuzzy replacement rewrites transcript tokens. Terminology correction uses request context and/or context-aware service post-processing.
V5: Filler policy executes at most once in service pipeline; desktop clients receive already-final semantic text.
V6: Optional post-processing failure returns raw Whisper text; required post-processing failure returns sanitized non-2xx response without fabricated transcript.
V7: Translation endpoint/extension has explicit source/target behavior, authentication, timeout, failure policy, and tests before any client exposes translation UI.
V8: Existing transcription clients sending only current OpenAI-compatible fields retain current behavior.
V9: Tokens, prompts, vocabulary context, and transcript bodies are absent from default logs; diagnostics contain lengths/timings/status only.
V10: Spoken technical separators align only matching raw/corrected word sequences, accept Unicode letters/digits, preserve unrelated separators, and lowercase joined identifiers except preserved uppercase acronym prefixes in numeric codes (V37).
V11: Clear Spanish and English technical cues reconstruct spoken hyphen and underscore commands through the full cleanup pipeline, including space-only LLM output, while ordinary-language uses remain unchanged.
V12: Valid bilingual list controls format Markdown without inventing a title: `lista de ítems` / `item list` creates bullets; `lista numerada` / `numbered list` creates numbering; `nuevo ítem` / `new item` separates either type; the immediately preceding clause is preserved as an introduction with an implicit colon.
V13: List formatting preserves source language plus every item's content, quantity, and order; control phrases disappear only in valid list context, ordinary-language uses remain prose, and comma-separated items are inferred only for clear enumerations.
V14: Cleanup rejects substantial word replacement for every nonempty transcript, including one-to-three-word phrases; existing punctuation, technical-literal, and Spanish marker repairs still pass.
V15: Enabled Qwen selector routes audio to resident Qwen worker; `language` and bounded `prompt` reach Qwen language/context inputs, Qwen stays loaded beside Whisper, and disabled selector returns 400.
V16: Qwen worker inherits device/cache configuration but never inherits Whisper's `LD_LIBRARY_PATH`; PyTorch resolves its own compatible CUDA/cuDNN libraries.
V17: ASR catalog lists Whisper and only enabled optional transcription engines, using their configured IDs; it excludes the cleanup LLM, requires bearer auth, and does not load models.
V18: GPU arbitration recognizes resident Whisper and Qwen workers as service-owned processes; neither blocks cleanup LLM startup after transcription, while unrelated GPU jobs remain external.
V19: Qwen decodes accepted AAC/M4A and WAV uploads to mono 16 kHz PCM WAV before model inference, keeps decoded audio only for that request, and never calls the model after decoder failure; Whisper routing is unchanged.
V20: Cleanup accepts digit formatting of equivalent spoken Spanish and English cardinal numbers through 999, including dotted sequences and zero components; it rejects changed numeric values and changed surrounding words.
V21: Explicit `deletreo ... fin de deletreo` / `spell ... end spelling` controls join Spanish or English letter names and single-letter transcripts into one word without consuming following speech; unclear or incomplete controls remain literal, spelled words survive cleanup, and block capitals become ordinary word case.
V22: List controls accept documented bullet/numbered aliases and next-item aliases while preserving item content, order, and introduction.
V23: Cleanup rejects invented words in short transcripts as well as lost words; sentence-leading Spanish `pregunta` deterministically produces `¿...?` punctuation around the original question content even when the LLM adds words or emits a statement.
V24: Audio history defaults off; enabled history preserves exact uploaded bytes, raw ASR text, final text, request/model metadata, and failed-request status under one server-generated ID; tokens, prompt content, filenames, and transcript bodies remain absent from logs.
V25: History directories use 0700 and files use 0600; finite positive count/age/byte limits evict oldest records on writes, startup, and periodic idle cleanup. Storage failures never fail transcription; invalid/unauthorized uploads create no records.
V26: Cleanup joins consecutive spoken Spanish or English single digits after an explicit hyphen/underscore in a clear technical code or isolated literal, preserving digit order and leading zeros; unchanged LLM output receives the same repair, altered digits or surrounding words are rejected, and ordinary counts remain unchanged.
V27: In clear technical literals with explicit separators, cleanup joins single-letter/spoken-digit/single-letter prefixes such as `b dos b` or `b two b` into `b2b` before safety comparison and separator repair; digit order, leading zeros, suffix words, and surrounding content are preserved, altered identifiers are rejected, and ordinary prose remains literal.

V28: Explicit project/proyecto context reconstructs spoken technical separators through full cleanup even when the LLM preserves spoken commands or emits spaces; ordinary prose remains literal and in-sentence technical cue casing follows source.
V29: Explicit class/clase followed by two to four name words ending in a conventional class-role suffix and a clear boundary joins PascalCase before LLM and safety comparison; exact source words and repetitions are protected after cleanup, inline-code wrappers are removed only around recognized names, existing identifiers and explicit separators remain intact, and ambiguous names or prose remain literal.
V30: Sentence-leading Spanish `pregunta` controls at transcript start, after sentence punctuation, or after line breaks deterministically mark only their following sentence as `¿...?`, including repeated commands and a period after the marker; ordinary in-sentence uses remain literal, model punctuation cannot expand the question boundary, and question words remain unchanged.
V31: Default cleanup instructions distinguish direct Spanish questions and conversational requests from indirect questions and ambiguous statements, ignore unreliable ASR periods as evidence of intent, preserve words, and include positive and negative examples; explicit indirect-question and ability-explanation prefixes reject invented interrogative punctuation or word loss unless source punctuation or a control establishes a question; offline tests verify behavior without a live model.
V32: Enabled successful cleanup deterministically formats explicit Spanish/English euro, dollar, and percent amounts as symbols, including unchanged LLM output; safety comparison preserves currency/unit identity, amount precision, and surrounding words while accepting equivalent currency prefix/suffix forms. Comparison equates spoken thousands and dot-grouped euro amounts with plain digits; article `un` before an amount stays. Ordinary currency mentions and unsupported spoken amounts remain literal; question and list formatting retain the complete quantity. Disabled/unavailable cleanup keeps its existing raw-text failure contract.

V33: Embedded English `hyphen`/`underscore` between name words deterministically formats lowercase identifiers without a nearby technical cue; ordinary punctuation mentions and ambiguous multiword class names remain literal. Prepare recognized separators before LLM cleanup so safety fallbacks retain the identifier; disabled/unavailable cleanup preserves its raw-text contract.

V34: Successful enabled cleanup prepares bounded adjacent preposition restarts marked by comma, ellipsis, or pause dash before model and safety comparison: a/al, de/del, on/in, in/on, and repeated prepositions retain the final choice and following content, including unchanged model output and numeric phrases. Alternatives, enumerations, quotations, code, spelling/list controls, meaningful corrections, and unmarked or ambiguous starts remain literal; disabled/unavailable cleanup retains raw-text failure contracts.

V35: Bounded Spanish explanatory/continuation clauses beginning with unaccented `que` plus no/ya/time cues, optionally after disculpa/perdona/perdón, remain declarative through cleanup; invented question punctuation and the explanatory `qué` accent are repaired while embedded interrogative accents and independent questions survive. Source question punctuation or an explicit pregunta control takes precedence; direct interrogative `qué` remains eligible for question formatting.
V36: Cleanup preserves existing Spanish haber conjugations, including person, tense, and mood. Changed forms are restored locally only when all surrounding normalized words align exactly; otherwise prepared source is returned. Accent/case formatting and a safe missing auxiliary insertion when no existing haber form is present retain their existing behavior.

V37: Enabled successful cleanup concatenates two or more separately spoken Spanish single-word cardinal or digit chunks after an explicit code separator, including mixed written chunks, before LLM and safety comparison; task/tarea/ticket/issue cues establish code context. Preserve chunk order, leading zeros, and source uppercase acronym prefixes in numeric codes, including existing codes and model-lowercased output; reject changed digits, prefixes, or surrounding words. Ordinary counts, conjunction-based or unsupported cardinals remain literal; disabled/unavailable cleanup retains raw failure behavior.

V38: Parakeet selector defaults disabled, returns 400 when disabled, appears in authenticated catalogs only when enabled, preserves explicit `whisper-1` and Qwen routing, and uses existing cleanup/history contracts without client changes.
V39: Parakeet worker decodes WAV/AAC/M4A to request-local mono 16 kHz PCM, removes temporary audio on success/failure, never forwards unsupported language/prompt/temperature options, and returns sanitized failures without audio/transcript contents in logs.
V40: Parakeet worker uses isolated Python/CUDA libraries and explicit GPU/cache configuration, overriding inherited Hugging Face hub cache aliases; optional shared-GPU mode stops local cleanup before inference and terminates nonresident worker before cleanup. Resident worker counts as service-owned; shutdown/failure cleans worker resources.
V41: Cleanup shutdown reaps owned children and treats Linux zombie PIDs as exited, so GPU handoff does not wait for the stop timeout after the process already released its resources.

V42: C++ Parakeet uses configured local library/GGUF, owns one reusable C-API context, frees returned strings on decode success/failure, and frees context on close. Its worker sees only its runtime library directory, never Whisper's libraries; Photon remains the default backend.
V43: Single-resident mode unloads only unselected ASR engines before inference, retains the selected warm worker through cleanup and repeated requests, serializes switches against in-flight inference, and preserves legacy independent-worker behavior when disabled. Same auth/catalog/history/cleanup contracts apply to C++ Parakeet.

V44: GPU process watcher excludes the service and its descendant workers/CPU audio decoders by parent ancestry; external matching GPU processes remain watched on cleanup-visible devices (V49). Missing/malformed/racing process metadata never crashes the watcher.
V45: Concurrency admission awaits available capacity without periodic polling, retains configured limits and sanitized 503 timeout behavior, and cancellation/timeouts never consume or leak slots. Initialize capacity per application lifespan/event loop.
V46: Cleanup requests use configured `ASR_POSTPROCESS_REPEAT_PENALTY` (legacy default 1.18) with neutral presence/frequency penalties; general chat retains its existing repetition policy. Cache, thinking and failure contracts remain intact.
V47: Local cleanup startup forwards opt-in `ASR_LLM_SPEC_TYPE` to llama-server; default none omits the flag for legacy-runtime compatibility. Copy speculation uses the existing model and preserves configured GPU placement.
V48: Opt-in cleanup edit validation deterministically rejects changed known Spanish conjugations sharing a lemma, lost valid verb accents and altered negation sequences. Bundled attributed conjugation data loads once without GPU/network; missing data retains prepared source. Other changed content receives one bounded same-model A/B audit of the changed words plus 15 shared words on each side; reject, invalid verdict or audit failure restores prepared source words per V64 before question repair. Accent-only verb changes pass when source has no accents and a non-verb word gains one. `ha` between an object pronoun and a participle needs no audit. Case/punctuation and equivalent numeric formatting skip audit; safe spelling/function-word repairs remain eligible. Local audits constrain output grammar and log no text.

V49: GPU watcher reserves cleanup only for matching external NVIDIA compute contexts on configured cleanup-visible GPUs; CPU-only FFmpeg and activity on other GPUs never evict or block cleanup. No fixed cooldown after GPU activity ends. Unwatched GPU jobs coexist without startup veto; service descendants stay exempt.

V50: Public-data scanner uses generic host/path/credential patterns, reports locations without matched values, and fails when Git file enumeration fails; empty repositories and sanitized placeholders pass.

V51: Configured cleanup prompt loads once at startup; missing, unreadable, invalid UTF-8 or blank files fail clearly without logging contents. Unset keeps built-in instructions; per-request overrides and deterministic formatting/safety checks remain intact. Installer ships the generic template without overwriting separately named custom prompts.

V52: Successful enabled cleanup deterministically formats explicit Spanish clock references as H:MM before model and safety comparison, including y media/cuarto, numeric minutes, menos and en punto. Preserve stated hour cycle without inferring AM/PM; reject changed times or surrounding words. Existing H:MM and bare numeric hours, durations, ambiguous and invalid phrases remain literal; disabled/unavailable cleanup retains raw failure contracts.

V53: Spanish-hinted Parakeet output containing Cyrillic retries once on the same loaded Parakeet model after appending 0.5 seconds of silence to decoded PCM; original speech samples remain identical. Empty, Cyrillic, or failed recovery returns sanitized 422 without evicting the warm worker. Other hints/scripts and ordinary Spanish keep existing routing. Never load another model for recovery; preserve initial/recovered history text and expose recovery timing without transcript logs.

V54: Successful enabled cleanup joins a bounded set of known Spanish imperative + lo forms only as standalone sentence commands, optionally introduced by a short affirmative or por favor. Prepare before model and safety guards; normalize copied model output. Preserve relative clauses, lo de/lo mismo/lo posible, articles, quoted mentions and ambiguous subjects. Disabled/unavailable cleanup retains raw failure contracts.

V55: Recording-leading comando / modo comando / command selects deterministic command dictation for that request only, even without optional cleanup. Symbols, explicit spaces, bilingual spelling with optional end marker at recording end, digits and explicit uppercase produce exact text without LLM rewriting or execution; invalid controls fail 422 without guessed output. Ordinary prose retains existing behavior. Audio JSON adds boolean verbatim=true only for valid commands; thin clients preserve exact insertion.

V56: Enabled successful cleanup prepares bounded Spanish prepositional phrase restarts before model and safety comparison: repeat a two-to-five-word prefix across comma, ellipsis or pause dash, with a final word of at least four letters changed by one letter; retain final spoken phrase even for copied model output or model attempts to restore the abandoned word. No vocabulary replacement; preserve verbs, quantities, identical repetitions, alternatives/enumerations, quotes/code, metalinguistic mentions and unrelated or unmarked changes. Disabled/unavailable cleanup retains raw failure contracts.

V57: Successful enabled list cleanup accepts `lista ordenada` as numbered-list control, ASR sentence punctuation after controls, and an optional first-item marker; preserve item sentence punctuation and trailing prose, require at least two nonempty items, reject empty interior/trailing items, and retain sequential numbering through model safety guards.

V58: Enabled cleanup joins identifier words around embedded `barra baja` and `guion bajo` without a technical cue. Preserve ordinary mentions and ambiguous class names. Keep the join when model output copies or removes spoken separators or a guard restores source text.
V59: Successful enabled cleanup preserves `punto` in Spanish numbered references after articles, contractions, demonstratives or possessives such as `el`, `al`, `del` and `ese`. Format supported spoken cardinals as digits. Restore the noun when cleanup drops it or joins it as a dot, and reject changed numbers. Preserve decimal, version, punctuation and explicit technical dictation.

V60: Check NVIDIA driver availability at startup and every 60 seconds when CUDA, optional GPU engines, or explicitly configured local NVIDIA cleanup is enabled; explicit override supports CPU-only or mixed hosts. Bounded 5s probe, no model loads, no raw diagnostics, log initial result and state changes, stop on shutdown. Readiness reports mismatch, missing tool, timeout and unavailable devices; liveness and inference policy unchanged.

V61: Successful enabled cleanup prepares embedded `espacio guion espacio` / `space dash space` / `space hyphen space` as literal spaced hyphens before model and safety comparison. Accept ASR punctuation before/between controls, already-written hyphen/en dash/em dash, repeated controls, and optional spoken period. A preceding ASR comma becomes a sentence boundary for a single final label and is otherwise removed. Preserve separator, preceding explicit punctuation, and source capitalization through model rewrites. Sentence-separated single final word is capitalized with no automatic final period. Individual symbol mentions, quoted controls and explicit sequence mentions remain literal; disabled/unavailable cleanup retains raw failure contracts.

V62: Optional heartbeat reporter never changes ASR inference or logs credentials/raw response bodies. Healthy GPU signals success; GPU unavailable, disabled or invalid health response signals explicit failure; unreachable or checking withholds ping for external timeout. Bounded HTTP requests and systemd runtime; only acknowledged pings count. Timer disabled until configured; no external calls in tests.

V63: Requests with missing, empty or unknown `model` use configured default engine; `auto` resolves to Parakeet when enabled, else Whisper, so Whisper-only hosts need no config change. `whisper-1` always selects Whisper; Qwen/Parakeet selectors unchanged. Default naming unknown or disabled engine fails startup clearly; no silent fallback. Default never loads at startup; `/health` reports `default_model`; catalogs unchanged.

V64: When a safety guard rejects changed words, restore the source words and keep the model's punctuation, capitals and question marks around them; undo only the offending word for verb changes. Return the source untouched when at most half the words match, a question word was invented, a question mark would be lost, or a currency/percent symbol differs. Diminutive and pronoun checks ignore accent-only changes.

V65: Opt-in `ASR_POSTPROCESS_EXAMPLE_TURNS` sends `Raw:`/`Clean:` examples after an `Examples:` heading as earlier chat turns and puts audit instructions in the last user message. Off, or without parsable examples, requests keep the single system prompt.

V66: Local cleanup startup appends opt-in `ASR_LLM_SERVER_EXTRA_ARGS` after its own arguments; default empty changes nothing.

V67: Opt-in `ASR_POSTPROCESS_QUESTION_CHECK` asks the cleanup model, after every guard, whether each remaining statement was asked: one bounded single-token call alone and, when still possible, one in context; mark it only when the mean Q probability reaches the threshold. Never ask about marked sentences, list items, one-word sentences, indirect questions, attached-pronoun orders or English sentences without a question opening. Context is at most 300 characters each side and `ASR_POSTPROCESS_QUESTION_CHECK_BUDGET` (default 2 s) stops further checks. Only punctuation and the first capital change; on failure or timeout marks already found stay and the rest is unchanged. Custom-instruction requests skip it. Logs counts and time, never text.

V68: Opt-in `ASR_LLM_RENDERED_PROMPTS` applies to local cleanup-mode requests only. The first request with a prefix uses chat completions; later ones send the rendered template with the new last message to `/completion`. A response that reused less than it processed forgets the prefix. Template failures keep chat completions; results keep the chat shape.

V69: Audio recordings made only of digits, number words, letters or mixed chunks return one joined string, letters uppercase, `verbatim=true`, no LLM, with cleanup enabled or not. Accept ASR commas, split tens (`30 y 4`) and invented hyphens between digits. Quantity lists, dates, decimals, measures, product names and short or ambiguous strings keep ordinary dictation. Leading `modo código` / `code mode` accepts any string of code parts; an unrecognized word falls back to ordinary dictation.
V70: With `ASR_PARAKEET_RESTRICTED_GGUF` configured, Parakeet output containing any letter outside English and Spanish, under any hint, retries once on the resident restricted copy with V53 padding. Output using only those letters is never altered or retried.

§T
id|status|task|detail|cites
T1|.|Document semantic ownership|Document audio endpoint response as final transcript and service ownership of vocabulary, cleanup, filler policy, correction, post-processing, and translation.|G1,G2,V5,V8
T2|.|Vocabulary context contract|Keep bounded `prompt` → Whisper `initial_prompt`; document recommended short same-language terminology context; test cap, forwarding, request isolation, and log redaction.|I.transcribe,V3,V9
T3|.|Unified cleanup pipeline|Use one internal cleanup path for audio and text endpoints; define filler/correction policy, prevent duplicate passes, and test fixed stage order plus fail-open/required behavior.|I.postprocess,V1,V2,V4,V5,V6
T4|.|Translation contract|Implement and document `POST /v1/audio/translations` for English or explicitly version arbitrary-target extension; keep translation disabled absent explicit request; test auth, language behavior, timeout, and failures.|I.translate,V1,V2,V7,V8
T5|.|Compatibility matrix|Test legacy transcription request, language hint, prompt context, post-processing disabled/enabled/unavailable, and explicit translation without GPU/network/live models.|C7,V1,V2,V3,V6,V7,V8
T6|x|Bilingual technical separators|Add symmetric Spanish/English technical cues, recover spoken hyphens/underscores from space-only cleanup output, and preserve ordinary-language uses.|I.postprocess,C3,C7,V10,V11
T7|x|Bilingual formatted lists|Add explicit bullet/numbered list controls, shared item separator, implicit introduction colon, conservative comma inference, output validation, and offline bilingual regression tests.|I.postprocess,C3,C7,V12,V13
T8|x|Optional Qwen3-ASR engine|Route model selector to resident Qwen worker, forward language/context, preserve Whisper default (superseded by T35), document isolated runtime and verify on host.|I.models,C8,V15
T9|x|ASR model catalog|Expose authenticated ASR-only model IDs so clients discover enabled engines without hardcoded choices.|I.catalog,G4,V17
T10|x|Decode Qwen client audio|Normalize uploaded AAC/M4A and WAV through FFmpeg before Qwen inference, remove temporary PCM after each request, and cover failure without GPU or model downloads.|I.transcribe,I.models,V19
T11|x|Protect numeric formatting|Canonicalize equivalent spoken cardinals for cleanup safety checks and test version numbers, surrounding words, and wrong values.|I.postprocess,V20
T12|x|Join explicitly spelled words|Prepare delimited Spanish/English spelling before cleanup, protect letter order and case, and test unknown or incomplete controls.|I.postprocess,V21
T13|x|Expand spoken list controls|Accept bullet/numbered and next-item voice aliases, document the syntax, and test output structure.|I.postprocess,V22
T14|x|Retain recent diagnostic audio|Add optional bounded local audio history, raw/final text and failure metadata, request IDs, idle expiry, private permissions, and offline regression tests.|I.history,I.transcribe,V8,V9,V24,V25

T15|x|Repair class and project literals|Recognize bilingual project cues; prepare and protect bounded PascalCase class-role names; test full cleanup, source cue case, and ambiguous prose.|I.postprocess,C3,C7,V28,V29
T16|x|Improve Spanish question formatting|Strengthen contextual question instructions; prepare and enforce sentence-scoped question controls; verify direct/indirect questions, repeated commands, fallback, and live text samples.|I.postprocess,C3,C7,V23,V30,V31
T17|x|Format quantity symbols consistently|Prepare explicit euro/dollar/percent amounts before cleanup, compare symbol identity during safety checks, normalize unchanged model output, and include units in question boundaries; verify bilingual amounts, precision, lists, ordinary mentions, and failure contracts.|I.postprocess,I.transcribe,C3,C7,V32

T18|x|Clean local speech restarts|Prepare and validate bilingual preposition restarts; preserve meaningful corrections, alternatives, literal contexts, and raw failure behavior; verify model corrections and unchanged output offline.|I.postprocess,I.transcribe,C3,C7,V34

T19|x|Preserve explanatory que and haber forms|Protect bounded explanatory clauses, retain explicit/direct questions and embedded accents, restore aligned haber conjugations, and verify reported text/audio cases plus offline regressions.|I.postprocess,I.transcribe,C3,C7,V35,V36

T20|x|Preserve numeric code chunks and acronym case|Prepare separate Spanish cardinal/digit chunks before cleanup; recognize ticket cues; preserve acronym case; test unchanged, numeric, spaced, wrong-value, leading-zero, and ordinary-prose output.|I.postprocess,I.transcribe,C3,C7,V26,V37

T21|x|Optional Parakeet Ultra engine|Add Photon worker, optional catalog/routing/config, shared-GPU handoff and deployment support; verify offline contracts plus live WAV/M4A with unchanged default (superseded by T35).|I.parakeet,I.catalog,I.transcribe,V38,V39,V40,V41

T22|x|Resident Ultra on Pascal|Support C++ runtime + Ultra GGUF; keep last selected ASR resident on one GPU, cleanup on its own GPU; verify context ownership, switching, audio formats, repeated requests, and live GPU residency.|I.parakeet,I.residency,I.transcribe,V38,V39,V42,V43

T23|x|Remove avoidable cleanup stalls|Exclude owned decoder descendants from GPU reservations; wake queued requests directly on slot release; verify external jobs, missing process metadata, prompt wakeup, timeout and cancellation.|I.transcribe,I.postprocess,V44,V45
T24|x|Configure cleanup repetition penalty|Expose cleanup-only repetition setting so deployed model profiles reproduce measured copy-preserving behavior; verify request payload isolation from general chat.|I.config,I.postprocess,C3,C7,V46
T25|x|Enable optional copy speculation|Expose local llama-server speculative type, preserve legacy default, deploy measured ngram-mod profile and verify live output parity plus ASR/cleanup residency.|I.config,I.postprocess,V43,V47
T26|x|Validate meaning-changing cleanup edits|Keep existing protections; audit changed wording and potentially meaningful accents with resident model, preserve failure fallback and formatting, test tense/person regressions and legitimate corrections, measure and deploy.|I.config,I.postprocess,C3,C7,V9,V48

T27|x|Scope GPU reservations to real shared-device users|Ignore CPU-only FFmpeg; scope NVIDIA queries to cleanup-visible devices; preserve hardware transcoding on separate GPU and remove fixed cooldown; verify offline and live media-server encode with warm cleanup.|I.config,I.residency,V44,V49

T28|x|Format Spanish clock references|Prepare explicit clock phrases before cleanup, normalize model output, protect values and context, verify offline and deployed text/audio.|I.postprocess,I.transcribe,C3,C7,V52

T29|x|Repair split standalone Spanish commands|Prepare bounded imperative enclitics before cleanup safeguards; verify copied and joined model output, ordinary lo clauses and failure contracts.|I.postprocess,I.transcribe,V54

T30|x|Dictate arbitrary terminal commands|Parse per-recording command prefix, symbols and spelling before optional cleanup; return exact insertion metadata; verify command grammar, rejected controls, request isolation and audio response offline.|I.transcribe,I.postprocess,V55,C7

T31|x|Retain final phrase in bounded speech restarts|Prepare repeated Spanish prepositional phrases before safety guards, preserve literal contexts, verify reported recording and copied model output.|I.postprocess,I.transcribe,V56,C3,C7

T32|x|Detect GPU driver readiness independently of liveness|Add periodic bounded probe and cached readiness endpoint; verify mismatch, healthy, CPU skip, lifecycle, and deploy.|I.gpu-health,V9,V60,C7
T33|x|Support inline spaced hyphens|Prepare and protect bilingual spaced separator controls; verify reported label, repetition, ordinary mentions, and failure contracts.|I.postprocess,V61,C7

T34|x|Report GPU readiness to external heartbeat monitor|Add opt-in independent user timer, sanitized status reporter, secret-excluding setup and offline tests.|I.healthchecks,V9,V60,V62,C7
T35|x|Default to Parakeet Ultra|Route requests without explicit engine through configurable default, keep `whisper-1` on Whisper, fail startup on disabled default, report default in health; verify offline and live Spanish request without model.|G3,C8,I.models,I.default,V38,V63
T36|x|Join dictated codes and phone numbers|Detect whole-recording codes before cleanup, add `modo código` prefix, verify with recognized speech samples and past transcripts.|I.transcribe,V55,V69

§B
id|date|cause|fix
B1|2026-07-13|ASCII-only guard rejected accented spoken identifiers; transcript-wide underscore repair rewrote unrelated hyphens|V10
B2|2026-07-30|Prompt omitted `barra baja`; technical cues lacked bilingual symmetry; repair missed space-only LLM output; safety guard counted `baja` as content|V11
B3|2026-09-23|Meaningful-word guard skipped phrases shorter than four words, allowing cleanup to translate short English transcripts; applying guard before Spanish marker restoration dropped valid punctuation|V14
B4|2026-09-23|Qwen worker inherited Whisper's cuDNN library path and failed GPU inference with `GET was unable to find an engine to execute this computation`|V16
B5|2026-09-23|GPU arbitration exempted the resident Whisper worker but classified the resident Qwen worker as external; required cleanup could not start after Qwen transcription and returned HTTP 500|V18
B6|2026-09-23|Qwen forwarded Android AAC/M4A to librosa 1.0 and libsndfile, which cannot decode that container and raised LibsndfileError|V19
B7|2026-09-25|Cleanup safety guard compared spoken number words against digits as unrelated tokens and restored raw transcript even when LLM produced equivalent 4.58.0|V20
B8|2026-09-25|English spelling control existed but parser recognized only literal letters and Spanish letter names; spoken English names remained unjoined|V21
B9|2026-09-28|Meaningful-word guard checked only retained input words, so cleanup could insert `por qué` into a short question; leading `pregunta` punctuation depended on LLM output|V23
B10|2026-09-30|Safety guard compared individually spoken code digits with a joined number as unequal content and discarded the entire correction, including the explicit hyphen|V26
B11|2026-09-30|Technical parser started at the last letter of a spaced alphanumeric prefix; safety guard treated `b dos b` and `b2b` as unequal content and restored unformatted table names|V27
B12|2026-10-02|Technical cue list omitted project/proyecto and restored explicitly spoken hyphens; class-role names had no deterministic joining and cleanup capitalized cue words|V28,V29
B13|2026-10-02|Live cleanup wrapped identifiers in inline code; class protection rejected equivalent formatting and restored prepared text with spoken separators|V28,V29
B14|2026-10-05|Question instructions lacked contextual direct/indirect examples; deterministic pregunta enforcement checked only transcript start and trusted model sentence boundaries|V30,V31
B15|2026-10-05|Question enforcement treated decimal points as sentence ends; live LLM ignored negative prompt examples and turned ability explanations or dime requests into direct questions|V30,V31
B16|2026-10-06|Safety comparison discarded currency symbols and counted currency words as lost content, restoring spoken amounts; deterministic question boundaries excluded trailing quantity symbols|V32
B17|2026-10-08|Separator confidence required a technical cue for embedded word-only identifiers, restoring spoken commands and allowing name capitalization; unprepared safety fallbacks could restore commands|V33
B18|2026-10-08|Cleanup prompt preserved abandoned prepositions; word-retention guard rejected deletion in short or numeric phrases, and unchanged model output had no restart repair|V34
B19|2026-10-14|Question protections omitted explanatory que clauses; broad word-retention threshold allowed single haber conjugation changes, turning correct ASR statements into questions with changed person or mood|V35,V36
B20|2026-10-21|Code repair accepted only single spoken digits and missed ticket cues; mixed cardinal chunks reached LLM, lost a zero, and failed safety comparison; generic identifier casing lowercased acronym prefixes|V37
B21|2026-10-29|New worker test used invalid grouped context-manager syntax; corrected mechanical typo, no new behavior invariant needed|V40
B22|2026-10-29|Cleanup stop treated unreaped zombie PID as live and waited 20 seconds during shared-GPU handoff; inherited hub cache alias also overrode the Parakeet cache path|V40,V41
B23|2026-10-29|GPU watcher matched service-owned CPU FFmpeg decoders as external work and could stop cleanup with a ten-second GPU reservation|V44
B24|2026-10-29|Concurrency admission polled a threading semaphore every 250 ms, delaying queued requests after capacity was already free|V45
B25|2026-10-29|Word-retention threshold accepted small tense/person substitutions in otherwise preserved prose; conjugation protection covered only haber|V48
B26|2026-10-29|One-token audit accepted a present-to-conditional substitution and removed repeated negation; model judgment alone cannot enforce conjugation/negation invariants|V48
B27|2026-10-29|Pinned conjugation data omitted common lemmas including tener and escribir; regression coverage required supplemental paradigms|V48
B28|2026-11-01|Process-name watcher evicted cleanup for unrelated CPU FFmpeg and transcoding on another GPU, then imposed a ten-second reservation|V49

B29|2026-11-01|Scanner leaked private host names in its denylist and returned success when process-substitution Git enumeration failed outside a repository|V50

B30|2026-11-02|Cleanup lacked explicit clock normalization; spoken fractional hours survived unchanged and safety comparison rejected equivalent H:MM output|V52

B31|2026-11-03|Parakeet automatically detected Russian for short Spanish audio despite the accepted es hint; cleanup preserved Cyrillic output|V53

B32|2026-11-03|Cross-engine Cyrillic recovery incurred model-switch latency; replaced with one same-model trailing-silence retry after real-audio probes recovered dolor; hard token masking and constrained beam search produced empty or numeric alternatives|V53

B33|2026-11-07|Parakeet split standalone impleméntalo into implementa lo; cleanup copied the split and pronoun/order safeguards rejected joined output without a prepared equivalent|V54

B34|2026-11-10|Verification invoked a relative virtualenv from parent workspace, so runner never started; reran from project root with absolute interpreter path|mechanical invocation error; no product invariant change
B35|2026-11-10|Restart preparation handled only adjacent prepositions; repeated corrected phrase survived model copying and safety guards rejected deleting the abandoned phrase|V56
B36|2026-11-10|Live cleanup treated the final tempo choice as a spelling error and restored tiempo after restart preparation; retain prepared phrase when model changes the selected wording|V56
B37|2026-11-13|List parser omitted lista ordenada, treated ASR periods as item content, rejected initial item markers without punctuation, and stripped trailing prose punctuation|V57
B38|2026-11-16|Embedded word-only separator confidence covered English only; Spanish pronoun guard could restore spoken separators from source text|V58
B39|2026-11-18|Missing lista de viñetas alias bypassed list preparation. Cleanup removed the controls and the word-order guard restored the raw paragraph.|V22
B40|2026-11-19|Technical literal detection treated digits after el punto as evidence of a dotted identifier and cleanup removed the noun.|V59
B41|2026-12-04|Updated NVIDIA userspace libraries mismatched loaded kernel driver; liveness stayed OK while cleanup stalled and Whisper failed.|V60
B42|2026-12-04|Normal cleanup lacked spaced separator controls; LLM retained espacio, substituted an en dash, and left the following name lowercase.|V61
B43|2026-12-04|Inline spacing parser rejected a comma immediately before the first spoken control, so cleanup retained espacio and substituted an en dash.|V61
B44|2026-12-23|One rejected word discarded every correction in the transcript, including recovered question marks; accents on `médico` counted as a removed diminutive and `mil quinientos` never matched 1.500.|V64
B45|2027-01-02|Silence retry kept Cyrillic for a one-word Spanish clip and its 503 was shown by the client as a busy GPU.|V53,V70

'''
python image_textual_metadata_generation/medic_caption_concept_triplet_generation.py
For parallel execution using multiple threads (safe for concurrent JSON writes):
python image_textual_metadata_generation/medic_caption_concept_triplet_generation.py --parallel

Requires a running Ollama instance with the llava model:
  ollama serve
  ollama pull llava

Recommended env vars before starting ollama serve (default NUM_PARALLEL auto-selects 1 or 4 — force 1):
  export OLLAMA_NUM_PARALLEL=1
  export OLLAMA_MAX_LOADED_MODELS=1
  export OLLAMA_KEEP_ALIVE=30m
  export OLLAMA_FLASH_ATTENTION=1

 python image_textual_metadata_generation/medic_caption_concept_triplet_generation.py --parallel --workers 8 --max-api-concurrent 1 --cooldown 0.2 --retries 2 --per-image-timeout 60 --skip-already-cached
'''

import argparse
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count

import pandas as pd
import requests
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.datasets.medic import MedicDisasterDataset
from utils import caption_utils
import constants

OLLAMA_BASE_URL = "http://localhost:11434"

_API_SEMAPHORE: threading.Semaphore = threading.Semaphore(1)
_COOLDOWN_SECONDS: float = 0.0
_MAX_IMAGE_RETRIES: int = 2
_PER_IMAGE_TIMEOUT: float = 120.0

_SHUTDOWN_REQUESTED = threading.Event()
_RESULTS_LOCK = threading.Lock()

# Consecutive failure tracking for watchdog
_CONSECUTIVE_FAILURES = 0
_CONSECUTIVE_FAILURES_LOCK = threading.Lock()
_MAX_CONSECUTIVE_FAILURES = 5

DISABLE_CAPTION_GENERATION = True 
DISABLE_CAPTION_TRIPLET_GENERATION = True 
DISABLE_COT_TRIPLET_GENERATION = False

def _check_ollama_health() -> bool:
    """Verify Ollama is reachable. Returns True if healthy."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        return True
    except Exception:
        return False


def _check_ollama_health_verbose() -> None:
    """Verbose health check at startup."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        llava_available = any("llava" in m for m in models)
        if not llava_available:
            print(f"WARNING: 'llava' not found in Ollama models: {models}")
            print("The script will attempt to pull the model on first request, which may be slow.")
        else:
            print("Ollama health check passed — llava model available.")
    except requests.ConnectionError:
        print(f"ERROR: Cannot connect to Ollama at {OLLAMA_BASE_URL}.")
        print("Make sure Ollama is running: `ollama serve`")
        sys.exit(1)
    except Exception as exc:
        print(f"WARNING: Ollama health check failed: {exc}")
        print("Proceeding anyway, but expect failures if the server is down.")


def _warmup_model() -> None:
    """Send a minimal request to pre-load LLaVA into GPU memory."""
    print("Warming up LLaVA model (loading into VRAM)...")
    try:
        tiny_image_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4"
            "2mP8/58BAwAI/AL+hc2rNAAAAABJRU5ErkJggg=="
        )
        payload = {
            "model": "llava",
            "prompt": "What is this?",
            "images": [tiny_image_b64],
            "keep_alive": "30m",
            "options": {"num_predict": 5},
        }
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=(15, 60),
            stream=False,
        )
        resp.raise_for_status()
        print("Model warmup complete — LLaVA is hot in VRAM.")
    except Exception as exc:
        print(f"WARNING: Model warmup failed: {exc}")
        print("First image may be slow while model loads.")


def _wait_for_ollama_recovery(max_wait: int = 120) -> bool:
    """Block until Ollama responds again, up to max_wait seconds.

    Returns True if recovered, False if gave up.
    """
    print(f"\n!!! Ollama appears stuck — waiting up to {max_wait}s for recovery...")
    start = time.monotonic()
    attempt = 0
    while time.monotonic() - start < max_wait:
        if _SHUTDOWN_REQUESTED.is_set():
            return False
        attempt += 1
        if _check_ollama_health():
            elapsed = time.monotonic() - start
            print(f"Ollama recovered after {elapsed:.1f}s (attempt {attempt})")
            time.sleep(2)
            return True
        time.sleep(3)

    print(f"Ollama did NOT recover after {max_wait}s. Continuing anyway...")
    return False


def _record_success():
    """Record a successful API call — resets the failure counter."""
    global _CONSECUTIVE_FAILURES
    with _CONSECUTIVE_FAILURES_LOCK:
        _CONSECUTIVE_FAILURES = 0


def _record_failure() -> bool:
    """Record a failed API call. Returns True if watchdog triggered."""
    global _CONSECUTIVE_FAILURES
    with _CONSECUTIVE_FAILURES_LOCK:
        _CONSECUTIVE_FAILURES += 1
        triggered = _CONSECUTIVE_FAILURES >= _MAX_CONSECUTIVE_FAILURES
        if triggered:
            _CONSECUTIVE_FAILURES = 0
        return triggered


def _print_ollama_tips() -> None:
    """Print tuning suggestions for the Ollama server."""
    print("\n--- Ollama Performance Tips ---")
    print("Set these ENV vars before starting Ollama (`ollama serve`):")
    print("  OLLAMA_NUM_PARALLEL=1        # IMPORTANT: default auto-selects 1 or 4 based on VRAM.")
    print("                               # Force 1 so LLaVA gets full VRAM and timeouts are clean.")
    print("  OLLAMA_MAX_LOADED_MODELS=1   # Keep only LLaVA loaded; evict other models immediately.")
    print("  OLLAMA_KEEP_ALIVE=30m        # Keep model in VRAM between requests.")
    print("  OLLAMA_FLASH_ATTENTION=1     # Faster attention on Ampere+ GPUs (3090, A100, etc).")
    print("")
    print("If using systemd: add to /etc/systemd/system/ollama.service under [Service]:")
    print("  Environment=OLLAMA_NUM_PARALLEL=1")
    print("  Environment=OLLAMA_MAX_LOADED_MODELS=1")
    print("  Environment=OLLAMA_KEEP_ALIVE=30m")
    print("  Environment=OLLAMA_FLASH_ATTENTION=1")
    print("-------------------------------\n")


def load_medic_data() -> pd.DataFrame:
    """Loads and combines the train, validation, and test dataframes for the MEDIC dataset."""
    print("Loading MEDIC dataset files...")
    train_df = pd.read_csv(
        f"{constants.PATH_MEDIC_DISASTER_DATASET_TSV_DIR}/MEDIC_train.tsv", sep="\t"
    )
    validation_df = pd.read_csv(
        f"{constants.PATH_MEDIC_DISASTER_DATASET_TSV_DIR}/MEDIC_dev.tsv", sep="\t"
    )
    test_df = pd.read_csv(
        f"{constants.PATH_MEDIC_DISASTER_DATASET_TSV_DIR}/MEDIC_test.tsv", sep="\t"
    )

    combined_df = pd.concat([train_df, validation_df, test_df], ignore_index=True)
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Loaded a total of {len(combined_df)} images.")
    return combined_df


def _validate_image_path(image_path: str) -> bool:
    """Return True if the image file exists and is non-empty."""
    if not os.path.isfile(image_path):
        return False
    if os.path.getsize(image_path) == 0:
        return False
    return True


def process_image(args: tuple) -> dict:
    """Process a single image: generate caption, triplets, and CoT triplets.

    Guaranteed to return — uses cooperative cancellation + SIGALRM backstop.
    Tracks consecutive failures and triggers Ollama watchdog recovery.
    Respects DISABLE_* flags — skips generation (no API calls, no JSON I/O).
    """
    image_id, image_path = args
    result = {
        "image_id": image_id,
        "caption_ok": DISABLE_CAPTION_GENERATION,
        "triplets_ok": DISABLE_CAPTION_TRIPLET_GENERATION,
        "cot_triplets_ok": DISABLE_COT_TRIPLET_GENERATION,
        "error": None,
    }

    if _SHUTDOWN_REQUESTED.is_set():
        return result

    if not _validate_image_path(image_path):
        result["error"] = f"Image file missing or empty: {image_path}"
        print(f"SKIP {image_id}: {result['error']}")
        return result

    print("--------------------------------")
    print("image_path", image_path)
    print("image_id", image_id)

    # --- Caption ---
    if not DISABLE_CAPTION_GENERATION:
        caption_failed = False
        try:
            with _API_SEMAPHORE:
                if _SHUTDOWN_REQUESTED.is_set():
                    return result
                caption = caption_utils.get_caption(
                    image_id=image_id,
                    image_file_path=image_path,
                    log=False,
                    timeout_seconds=_PER_IMAGE_TIMEOUT,
                )
            print("caption", caption)
            result["caption_ok"] = bool(caption)
            if caption:
                _record_success()
            else:
                caption_failed = True
        except Exception as e:
            caption_failed = True
            msg = str(e)
            if "timed out" in msg.lower() or "timeout" in msg.lower():
                msg = f"caption timed out after {_PER_IMAGE_TIMEOUT}s"
                print(f"TIMEOUT {image_id}: {msg}")
            else:
                print(f"Error generating caption for {image_id}: {e}")
            result["error"] = msg

        if caption_failed:
            watchdog_triggered = _record_failure()
            if watchdog_triggered and not _SHUTDOWN_REQUESTED.is_set():
                _wait_for_ollama_recovery()

        if _SHUTDOWN_REQUESTED.is_set():
            return result

        if _COOLDOWN_SECONDS > 0:
            time.sleep(_COOLDOWN_SECONDS)

    # --- Concept triplets ---
    if not DISABLE_CAPTION_TRIPLET_GENERATION:
        triplets_failed = False
        try:
            with _API_SEMAPHORE:
                if _SHUTDOWN_REQUESTED.is_set():
                    return result
                triplets = caption_utils.get_concept_triplets(
                    image_id=image_id,
                    image_file_path=image_path,
                    log=False,
                    timeout_seconds=_PER_IMAGE_TIMEOUT,
                )
            print("triplets", triplets)
            result["triplets_ok"] = bool(triplets)
            if triplets:
                _record_success()
            else:
                triplets_failed = True
        except Exception as e:
            triplets_failed = True
            msg = str(e)
            if "timed out" in msg.lower() or "timeout" in msg.lower():
                msg = f"triplets timed out after {_PER_IMAGE_TIMEOUT}s"
                print(f"TIMEOUT {image_id}: {msg}")
            else:
                print(f"Error generating triplets for {image_id}: {e}")
            err = result.get("error")
            result["error"] = f"{err}; {msg}" if err else msg

        if triplets_failed:
            watchdog_triggered = _record_failure()
            if watchdog_triggered and not _SHUTDOWN_REQUESTED.is_set():
                _wait_for_ollama_recovery()

        if _SHUTDOWN_REQUESTED.is_set():
            return result

        if _COOLDOWN_SECONDS > 0:
            time.sleep(_COOLDOWN_SECONDS)

    # --- CoT triplets ---
    if not DISABLE_COT_TRIPLET_GENERATION:
        cot_failed = False
        try:
            with _API_SEMAPHORE:
                if _SHUTDOWN_REQUESTED.is_set():
                    return result
                cot_triplets = caption_utils.get_cot_triplets(
                    image_id=image_id,
                    image_file_path=image_path,
                    log=False,
                    timeout_seconds=_PER_IMAGE_TIMEOUT,
                )
            print("cot_triplets", cot_triplets)
            result["cot_triplets_ok"] = bool(cot_triplets)
            if cot_triplets:
                _record_success()
            else:
                cot_failed = True
        except Exception as e:
            cot_failed = True
            msg = str(e)
            if "timed out" in msg.lower() or "timeout" in msg.lower():
                msg = f"cot_triplets timed out after {_PER_IMAGE_TIMEOUT}s"
                print(f"TIMEOUT {image_id}: {msg}")
            else:
                print(f"Error generating CoT triplets for {image_id}: {e}")
            err = result.get("error")
            result["error"] = f"{err}; {msg}" if err else msg

        if cot_failed:
            watchdog_triggered = _record_failure()
            if watchdog_triggered and not _SHUTDOWN_REQUESTED.is_set():
                _wait_for_ollama_recovery()

        if _COOLDOWN_SECONDS > 0:
            time.sleep(_COOLDOWN_SECONDS)

    print("--------------------------------")
    return result


def _build_process_args(df: pd.DataFrame) -> list:
    """Pre-compute (image_id, image_path) for every row."""
    args = []
    for index, row in df.iterrows():
        image_id = MedicDisasterDataset.get_image_id(df, index)
        image_path = (
            f"{constants.PATH_MEDIC_DISASTER_DATASET_BASE_PATH}/{row['image_path']}"
        )
        args.append((image_id, image_path))
    return args


def _filter_cached(process_args: list) -> tuple:
    """Return (uncached_args, skipped_count) by checking existing JSON cache.

    Disabled generation types are treated as already-cached (no JSON reads).
    """
    uncached = []
    skipped = 0
    for image_id, image_path in process_args:
        has_caption = DISABLE_CAPTION_GENERATION or caption_utils.check_if_caption_exists(str(image_id))
        has_triplets = DISABLE_CAPTION_TRIPLET_GENERATION or caption_utils.check_if_caption_triplet_exists(str(image_id))
        has_cot = DISABLE_COT_TRIPLET_GENERATION or caption_utils.check_if_cot_triplet_exists(str(image_id))
        if has_caption and has_triplets and has_cot:
            skipped += 1
        else:
            uncached.append((image_id, image_path))
    return uncached, skipped


def _print_summary(
    total: int,
    failed_captions: list,
    failed_triplets: list,
    failed_cot_triplets: list,
    file_errors: list,
    skipped: int = 0,
    elapsed: float = 0,
) -> None:
    processed = total - skipped
    actually_attempted = processed - len(file_errors)
    failed_caption_set = set(failed_captions) - set(file_errors)
    failed_triplet_set = set(failed_triplets) - set(file_errors)
    failed_cot_set = set(failed_cot_triplets) - set(file_errors)
    caption_ok = actually_attempted - len(failed_caption_set)
    triplets_ok = actually_attempted - len(failed_triplet_set)
    cot_ok = actually_attempted - len(failed_cot_set)

    print("\n=== Generation Summary ===")
    print(f"Total images in dataset: {total}")
    if skipped:
        print(f"Skipped (cached)       : {skipped}")
    print(f"Processed this run     : {processed}")
    if not DISABLE_CAPTION_GENERATION:
        print(f"Captions succeeded     : {caption_ok}/{processed}")
    else:
        print("Captions               : DISABLED")
    if not DISABLE_CAPTION_TRIPLET_GENERATION:
        print(f"Triplets succeeded     : {triplets_ok}/{processed}")
    else:
        print("Triplets               : DISABLED")
    if not DISABLE_COT_TRIPLET_GENERATION:
        print(f"CoT triplets succeeded : {cot_ok}/{processed}")
    else:
        print("CoT triplets           : DISABLED")
    if elapsed > 0 and processed > 0:
        actual_processed = max(processed - len(file_errors), 1)
        avg = elapsed / actual_processed
        print(f"Avg time per image     : {avg:.2f}s")
        print(f"Total elapsed          : {elapsed:.1f}s ({elapsed/3600:.1f}h)")

    if file_errors:
        preview = file_errors[:10]
        suffix = f" ... (+{len(file_errors) - 10} more)" if len(file_errors) > 10 else ""
        print(f"File errors (missing)  : {len(file_errors)} — {preview}{suffix}")

    if failed_captions:
        preview = failed_captions[:10]
        suffix = f" ... (+{len(failed_captions) - 10} more)" if len(failed_captions) > 10 else ""
        print(f"Failed caption IDs     : {preview}{suffix}")

    if failed_triplets:
        preview = failed_triplets[:10]
        suffix = f" ... (+{len(failed_triplets) - 10} more)" if len(failed_triplets) > 10 else ""
        print(f"Failed triplet IDs     : {preview}{suffix}")

    if failed_cot_triplets:
        preview = failed_cot_triplets[:10]
        suffix = f" ... (+{len(failed_cot_triplets) - 10} more)" if len(failed_cot_triplets) > 10 else ""
        print(f"Failed CoT triplet IDs : {preview}{suffix}")

    if _SHUTDOWN_REQUESTED.is_set():
        print("Run was interrupted by user (Ctrl+C). Re-run to process remaining images.")
    elif not failed_captions and not failed_triplets and not failed_cot_triplets and not file_errors:
        print("All generations succeeded.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate and cache captions and concept triplets for the MEDIC dataset. "
            "Connects to a local Ollama server (http://localhost:11434) with the 'llava' model."
        )
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Enable multi-threaded generation (safe concurrent JSON writes).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(cpu_count(), 4),
        help="Number of worker threads in parallel mode. Defaults to min(CPU count, 4).",
    )
    parser.add_argument(
        "--max-api-concurrent",
        type=int,
        default=1,
        dest="max_api_concurrent",
        help=(
            "Maximum simultaneous Ollama API calls across all workers (default: 1). "
            "Increase only if OLLAMA_NUM_PARALLEL > 1 and you have sufficient VRAM."
        ),
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=0.0,
        help="Seconds to sleep after each Ollama API call (default: 0).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Number of retry rounds for failed images (default: 2).",
    )
    parser.add_argument(
        "--skip-already-cached",
        action="store_true",
        dest="skip_already_cached",
        help="Skip images that already have both caption and triplets cached.",
    )
    parser.add_argument(
        "--per-image-timeout",
        type=float,
        default=120.0,
        dest="per_image_timeout",
        help=(
            "Maximum seconds for caption or triplet generation per image (default: 120). "
            "Uses cooperative cancellation + SIGALRM hard backstop."
        ),
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        dest="no_warmup",
        help="Skip the model warmup request at startup.",
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=5,
        dest="max_consecutive_failures",
        help=(
            "After this many consecutive failures, pause and wait for Ollama to "
            "recover before continuing (default: 5). Prevents burning through the "
            "queue when Ollama is in a bad state."
        ),
    )
    args = parser.parse_args()

    global _API_SEMAPHORE, _COOLDOWN_SECONDS, _MAX_IMAGE_RETRIES, _PER_IMAGE_TIMEOUT
    global _MAX_CONSECUTIVE_FAILURES
    _API_SEMAPHORE = threading.Semaphore(args.max_api_concurrent)
    _COOLDOWN_SECONDS = args.cooldown
    _MAX_IMAGE_RETRIES = args.retries
    _PER_IMAGE_TIMEOUT = args.per_image_timeout
    _MAX_CONSECUTIVE_FAILURES = args.max_consecutive_failures

    def _signal_handler(sig, frame):
        if _SHUTDOWN_REQUESTED.is_set():
            print("\nForce quit.")
            sys.exit(1)
        print("\nShutdown requested — finishing current tasks and saving progress...")
        _SHUTDOWN_REQUESTED.set()

    signal.signal(signal.SIGINT, _signal_handler)

    all_disabled = DISABLE_CAPTION_GENERATION and DISABLE_CAPTION_TRIPLET_GENERATION and DISABLE_COT_TRIPLET_GENERATION
    if not all_disabled:
        _check_ollama_health_verbose()
        _print_ollama_tips()
        if not args.no_warmup:
            _warmup_model()
    else:
        print("All generation types are disabled — skipping Ollama checks.")

    caption_utils.set_caption_logging(False)

    df = load_medic_data()
    all_args = _build_process_args(df)
    total_images = len(all_args)

    skipped = 0
    if args.skip_already_cached:
        print("Checking cache for already-processed images...")
        process_args, skipped = _filter_cached(all_args)
        print(f"Skipping {skipped} already-cached images. {len(process_args)} to process.")
    else:
        process_args = all_args

    if not process_args:
        print("Nothing to do — dataset is empty.")
        _print_summary(total_images, [], [], [], [], skipped=skipped)
        return

    failed_captions: list = []
    failed_triplets: list = []
    failed_cot_triplets: list = []
    file_errors: list = []

    def _handle_result(result: dict) -> None:
        with _RESULTS_LOCK:
            if result["error"] and "missing or empty" in result["error"]:
                file_errors.append(result["image_id"])
                return
            if not result["caption_ok"]:
                failed_captions.append(result["image_id"])
            if not result["triplets_ok"]:
                failed_triplets.append(result["image_id"])
            if not result["cot_triplets_ok"]:
                failed_cot_triplets.append(result["image_id"])

    def _run_batch(batch: list, desc: str) -> list:
        """Run a batch of image args. Returns list of image args that need retry."""
        needs_retry = []

        def _needs_retry(result: dict) -> bool:
            any_failed = (
                not result["caption_ok"]
                or not result["triplets_ok"]
                or not result["cot_triplets_ok"]
            )
            return (
                any_failed
                and result["error"]
                and "missing or empty" not in result["error"]
            )

        if args.parallel:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(process_image, arg): arg for arg in batch}
                with tqdm(total=len(batch), desc=desc) as pbar:
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                            _handle_result(result)
                            if _needs_retry(result):
                                needs_retry.append(futures[future])
                        except Exception as e:
                            arg = futures[future]
                            print(f"Unhandled error for {arg[0]}: {e}")
                            with _RESULTS_LOCK:
                                if not DISABLE_CAPTION_GENERATION:
                                    failed_captions.append(arg[0])
                                if not DISABLE_CAPTION_TRIPLET_GENERATION:
                                    failed_triplets.append(arg[0])
                                if not DISABLE_COT_TRIPLET_GENERATION:
                                    failed_cot_triplets.append(arg[0])
                            needs_retry.append(arg)
                        pbar.update(1)

                        if _SHUTDOWN_REQUESTED.is_set():
                            print("Cancelling remaining tasks...")
                            for f in futures:
                                f.cancel()
                            break
        else:
            for arg in tqdm(batch, desc=desc):
                if _SHUTDOWN_REQUESTED.is_set():
                    break
                result = process_image(arg)
                _handle_result(result)
                if _needs_retry(result):
                    needs_retry.append(arg)

        return needs_retry

    if args.parallel:
        print(f"Starting parallel generation with {args.workers} threads...")
    else:
        print("Starting serial generation...")

    t_start = time.monotonic()
    retry_queue = _run_batch(process_args, "Generating Metadata")

    for retry_attempt in range(1, _MAX_IMAGE_RETRIES + 1):
        if _SHUTDOWN_REQUESTED.is_set():
            break
        if not retry_queue:
            break

        backoff_delay = min(2 ** retry_attempt, 10)
        print(
            f"\nRetry attempt {retry_attempt}/{_MAX_IMAGE_RETRIES}: "
            f"{len(retry_queue)} images to retry (backoff {backoff_delay}s)..."
        )
        time.sleep(backoff_delay)

        # Verify Ollama is healthy before retrying
        if not _check_ollama_health():
            _wait_for_ollama_recovery()

        retry_ids = {arg[0] for arg in retry_queue}
        with _RESULTS_LOCK:
            failed_captions[:] = [fid for fid in failed_captions if fid not in retry_ids]
            failed_triplets[:] = [fid for fid in failed_triplets if fid not in retry_ids]
            failed_cot_triplets[:] = [fid for fid in failed_cot_triplets if fid not in retry_ids]

        retry_queue = _run_batch(
            retry_queue, f"Retry {retry_attempt}/{_MAX_IMAGE_RETRIES}"
        )

    elapsed = time.monotonic() - t_start
    _print_summary(total_images, failed_captions, failed_triplets, failed_cot_triplets, file_errors, skipped=skipped, elapsed=elapsed)


if __name__ == "__main__":
    main()

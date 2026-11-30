"""Vaihe 1: Datan keräys Ylen vaalikoneen julkisesta JSON-rajapinnasta Helsingin vaalipiirille."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CANDIDATES_DIR = RAW_DIR / "candidates"

DEFAULT_BASE_URL = "https://old-vaalikone.yle.fi/vaalikone/eduskuntavaalit2023/api/public"


def get_base_url() -> str:
    """Palauttaa Ylen vaalikoneen API-juuripolun ympäristömuuttujasta tai oletusarvosta."""
    url = os.getenv("YLE_API_BASE_URL", "").strip()
    if not url:
        url = DEFAULT_BASE_URL
    return url.rstrip("/")


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=6.0),
    retry=retry_if_exception_type((requests.RequestException, ValueError)),
)
def fetch_json(session: requests.Session, url: str, timeout: float = 15.0) -> Any:
    """Hakee JSON-datan annetusta URL-osoitteesta tenacity-uudelleenyrityksillä."""
    headers = {
        "Accept": "application/json",
        "User-Agent": "HelsinkiVaalikoneAnalyysi/1.0 (Research & Analytics)",
    }
    resp = session.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def resolve_helsinki_constituency(constituencies: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Etsii Helsingin vaalipiirin /constituencies-vastauksesta tukien eri JSON-skeemoja."""
    forced_id = os.getenv("YLE_CONSTITUENCY_ID", "").strip()
    if forced_id.isdigit():
        cid = int(forced_id)
        for c in constituencies:
            if c.get("id") == cid:
                return c

    target_names = {"helsinki", "helsingin vaalipiiri", "helsingfors"}
    target_env = os.getenv("YLE_CONSTITUENCY_NAME", "").strip().lower()
    if target_env:
        target_names.add(target_env)

    for c in constituencies:
        name_fi = ""
        if isinstance(c.get("name"), dict):
            name_fi = str(c["name"].get("fi", "")).strip().lower()
        elif c.get("name_fi"):
            name_fi = str(c.get("name_fi", "")).strip().lower()
        elif isinstance(c.get("name"), str):
            name_fi = c["name"].strip().lower()

        if name_fi in target_names or "helsinki" in name_fi or "helsingin vaalipiiri" in name_fi:
            return c

    # Jos listassa on id=1 ja muita ei löytynyt, käytetään id=1 varalla
    for c in constituencies:
        if c.get("id") == 1:
            return c

    raise RuntimeError("Helsingin vaalipiiriä ei löytynyt /constituencies-rajapinnasta.")


def save_json_atomic(path: Path, data: Any) -> None:
    """Tallentaa JSON-tiedoston atomisesti väliaikaistiedoston kautta."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def load_cached_json(path: Path) -> Optional[Any]:
    """Lataa JSON-tiedoston välimuistista, jos se on olemassa ja ehjä."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Välimuistitiedosto %s on vioittunut (%s), haetaan uudelleen.", path, exc)
        return None


def ingest_helsinki_data(
    max_candidates: Optional[int] = None,
    sleep_seconds: float = 0.15,
    max_workers: int = 5,
    force_refresh_meta: bool = False,
) -> Dict[str, Any]:
    """Suorittaa Helsingin vaalipiirin datankeruun paikallista välimuistia hyödyntäen."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    base_url = get_base_url()
    logger.info("Käytetään Ylen API-juuripolkua: %s", base_url)

    session = requests.Session()

    # 1. Vaalipiirit (constituencies)
    constituencies_path = RAW_DIR / "constituencies.json"
    constituencies = None if force_refresh_meta else load_cached_json(constituencies_path)
    if constituencies is None:
        logger.info("Haetaan vaalipiirit: %s/constituencies", base_url)
        constituencies = fetch_json(session, f"{base_url}/constituencies")
        save_json_atomic(constituencies_path, constituencies)

    helsinki = resolve_helsinki_constituency(constituencies)
    cid = helsinki["id"]
    cname = helsinki.get("name_fi") or (
        helsinki.get("name", {}).get("fi") if isinstance(helsinki.get("name"), dict) else "Helsinki"
    )
    logger.info("Varmistettu kohdevaalipiiri: %s (constituency_id = %s, official_id = %s)", cname, cid, helsinki.get("official_id"))

    # 2. Kysymykset (questions)
    questions_path = RAW_DIR / "questions.json"
    questions = None if force_refresh_meta else load_cached_json(questions_path)
    if questions is None:
        logger.info("Haetaan kysymykset: %s/constituencies/%s/questions", base_url, cid)
        time.sleep(sleep_seconds)
        questions = fetch_json(session, f"{base_url}/constituencies/{cid}/questions")
        save_json_atomic(questions_path, questions)

    # 3. Puolueet (parties)
    parties_path = RAW_DIR / "parties.json"
    parties = None if force_refresh_meta else load_cached_json(parties_path)
    if parties is None:
        logger.info("Haetaan puolueet: %s/constituencies/%s/parties", base_url, cid)
        time.sleep(sleep_seconds)
        parties = fetch_json(session, f"{base_url}/constituencies/{cid}/parties")
        save_json_atomic(parties_path, parties)

    # 4. Ehdokaslista (candidates)
    candidates_list_path = RAW_DIR / "candidates_list.json"
    candidates_list = None if force_refresh_meta else load_cached_json(candidates_list_path)
    if candidates_list is None:
        logger.info("Haetaan ehdokaslista: %s/constituencies/%s/candidates", base_url, cid)
        time.sleep(sleep_seconds)
        candidates_list = fetch_json(session, f"{base_url}/constituencies/{cid}/candidates")
        save_json_atomic(candidates_list_path, candidates_list)

    total_available = len(candidates_list)
    if max_candidates is not None and max_candidates > 0:
        candidates_to_process = candidates_list[:max_candidates]
    else:
        candidates_to_process = candidates_list

    logger.info(
        "Helsingin ehdokkaita yhteensä: %d (käsitellään: %d)",
        total_available,
        len(candidates_to_process),
    )

    # 5. Yksittäisten ehdokkaiden profiilit ja avoimet perustelut
    semaphore = threading.Semaphore(max_workers)
    thread_local = threading.local()

    def get_thread_session() -> requests.Session:
        if not hasattr(thread_local, "session"):
            thread_local.session = requests.Session()
        return thread_local.session

    def fetch_single_candidate(cand_summary: Dict[str, Any]) -> Tuple[int, bool]:
        cand_id = int(cand_summary["id"])
        cand_path = CANDIDATES_DIR / f"{cand_id}.json"
        cached = load_cached_json(cand_path)
        if cached is not None:
            return cand_id, False

        with semaphore:
            time.sleep(sleep_seconds)
            s = get_thread_session()
            url = f"{base_url}/constituencies/{cid}/candidates/{cand_id}"
            data = fetch_json(s, url)
            save_json_atomic(cand_path, data)
            return cand_id, True

    fetched_count = 0
    cached_count = 0
    failed_ids: List[int] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_single_candidate, c): c["id"]
            for c in candidates_to_process
        }
        for idx, future in enumerate(as_completed(futures), start=1):
            cand_id = futures[future]
            try:
                _, was_fetched = future.result()
                if was_fetched:
                    fetched_count += 1
                else:
                    cached_count += 1
            except Exception as exc:
                logger.error("Virhe haettaessa ehdokasta %s: %s", cand_id, exc)
                failed_ids.append(cand_id)

            if idx % 100 == 0 or idx == len(candidates_to_process):
                logger.info(
                    "Edistyminen: %d/%d (ladattu API:sta: %d, välimuistista: %d, virheitä: %d)",
                    idx,
                    len(candidates_to_process),
                    fetched_count,
                    cached_count,
                    len(failed_ids),
                )

    summary = {
        "constituency_id": cid,
        "constituency_name": cname,
        "total_candidates": total_available,
        "processed_candidates": len(candidates_to_process),
        "fetched_from_api": fetched_count,
        "loaded_from_cache": cached_count,
        "failed_ids": failed_ids,
    }
    logger.info("Vaihe 1 valmis: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Hae Ylen vaalikoneen Helsingin data välimuistiin.")
    parser.add_argument("--limit", type=int, default=None, help="Rajoita haettavien ehdokkaiden määrää (oletus: kaikki).")
    parser.add_argument("--sleep", type=float, default=0.15, help="Viive pyyntöjen välillä sekunteina (oletus: 0.15).")
    parser.add_argument("--workers", type=int, default=5, help="Rinnakkaisten hakujen maksimimäärä (oletus: 5).")
    parser.add_argument("--force-meta", action="store_true", help="Pakota metatietojen (kysymykset, puolueet) uudelleenhaku.")
    args = parser.parse_args()

    ingest_helsinki_data(
        max_candidates=args.limit,
        sleep_seconds=args.sleep,
        max_workers=args.workers,
        force_refresh_meta=args.force_meta,
    )


if __name__ == "__main__":
    main()

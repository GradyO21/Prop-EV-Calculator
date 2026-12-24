# %% [Cell 1] Imports, 60-Player Registry & Directory Setup
import os
import re
import io
import json
import base64
import unicodedata
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Automatically create the data/lines/ and data/screenshots/ folders
LINES_DIR = Path("data/lines")
SCREENSHOTS_DIR = Path("data/screenshots")
LINES_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

LOG = LINES_DIR / "lines_log.csv"
TODAY_CSV = LINES_DIR / "lines_today.csv"
REG = LINES_DIR / "player_registry.csv"

# 60-Player Registry & Team Map (matches EV model registry)
BUILTIN_PLAYER_REGISTRY: Dict[int, str] = {
    1628983: "Shai Gilgeous-Alexander", 203999: "Nikola Jokic", 1629029: "Luka Doncic",
    1628369: "Jayson Tatum", 203507: "Giannis Antetokounmpo", 201939: "Stephen Curry",
    1630162: "Anthony Edwards", 1628973: "Jalen Brunson", 1626164: "Devin Booker",
    1627759: "Jaylen Brown", 1628389: "Bam Adebayo", 1630596: "Evan Mobley",
    1628384: "OG Anunoby", 1628404: "Josh Hart", 1629639: "Tyler Herro",
    1630178: "Tyrese Maxey", 1627734: "Domantas Sabonis", 1629008: "Michael Porter Jr.",
    1630559: "Austin Reaves", 1629675: "Naz Reid", 201142: "Kevin Durant",
    2544: "LeBron James", 203076: "Anthony Davis", 203954: "Joel Embiid",
    1628378: "Donovan Mitchell", 1629027: "Trae Young", 203081: "Damian Lillard",
    1628368: "De'Aaron Fox", 1629630: "Ja Morant", 1629627: "Zion Williamson",
    1630169: "Tyrese Haliburton", 1630595: "Cade Cunningham", 1631094: "Paolo Banchero",
    1641705: "Victor Wembanyama", 1631114: "Jalen Williams", 202681: "Kyrie Irving",
    1627783: "Pascal Siakam", 1630532: "Franz Wagner", 1630578: "Alperen Sengun",
    1630224: "Jalen Green", 1628991: "Jaren Jackson Jr.", 1627742: "Brandon Ingram",
    1628374: "Lauri Markkanen", 1630567: "Scottie Barnes", 1630163: "LaMelo Ball",
    1630552: "Jalen Johnson", 203897: "Zach LaVine", 1629632: "Coby White",
    1630560: "Cam Thomas", 1629661: "Cameron Johnson", 1629673: "Jordan Poole",
    1628398: "Kyle Kuzma", 1630702: "Anfernee Simons", 1629628: "Jerami Grant",
    1630170: "Devin Vassell", 201935: "James Harden", 1626181: "Norman Powell",
    1630228: "Jonathan Kuminga", 1630193: "Immanuel Quickley", 1630591: "Jalen Suggs",
}

BUILTIN_PLAYER_TEAMS: Dict[int, str] = {
    1628983: "OKC", 203999: "DEN", 1629029: "DAL", 1628369: "BOS", 203507: "MIL",
    201939: "GSW", 1630162: "MIN", 1628973: "NYK", 1626164: "PHX", 1627759: "BOS",
    1628389: "MIA", 1630596: "CLE", 1628384: "NYK", 1628404: "NYK", 1629639: "MIA",
    1630178: "PHI", 1627734: "SAC", 1629008: "DEN", 1630559: "LAL", 1629675: "MIN",
    201142: "PHX", 2544: "LAL", 203076: "LAL", 203954: "PHI", 1628378: "CLE",
    1629027: "ATL", 203081: "MIL", 1628368: "SAC", 1629630: "MEM", 1629627: "NOP",
    1630169: "IND", 1630595: "DET", 1631094: "ORL", 1641705: "SAS", 1631114: "OKC",
    202681: "DAL", 1627783: "IND", 1630532: "ORL", 1630578: "HOU", 1630224: "HOU",
    1628991: "MEM", 1627742: "NOP", 1628374: "UTA", 1630567: "TOR", 1630163: "CHA",
    1630552: "ATL", 203897: "CHI", 1629632: "CHI", 1630560: "BKN", 1629661: "BKN",
    1629673: "WAS", 1628398: "WAS", 1630702: "POR", 1629628: "POR", 1630170: "SAS",
    201935: "LAC", 1626181: "LAC", 1630228: "GSW", 1630193: "TOR", 1630591: "ORL",
}

VALID_NBA_TEAMS = {
    'ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GSW',
    'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NOP', 'NYK',
    'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS'
}

TEAM_ALIASES = {
    'GS': 'GSW', 'WARRIORS': 'GSW', 'NY': 'NYK', 'KNICKS': 'NYK',
    'NO': 'NOP', 'PELICANS': 'NOP', 'SA': 'SAS', 'SPURS': 'SAS',
    'LAKERS': 'LAL', 'CLIPPERS': 'LAC', 'CELTICS': 'BOS', 'NUGGETS': 'DEN',
    'THUNDER': 'OKC', 'BUCKS': 'MIL', 'SIXERS': 'PHI', '76ERS': 'PHI',
    'SUNS': 'PHX', 'MAVS': 'DAL', 'MAVERICKS': 'DAL', 'WOLVES': 'MIN',
    'TIMBERWOLVES': 'MIN', 'HEAT': 'MIA', 'CAVS': 'CLE', 'CAVALIERS': 'CLE',
    'KINGS': 'SAC', 'PACERS': 'IND', 'MAGIC': 'ORL', 'HAWKS': 'ATL',
    'BULLS': 'CHI', 'NETS': 'BKN', 'RAPTORS': 'TOR', 'ROCKETS': 'HOU',
    'GRIZZLIES': 'MEM', 'JAZZ': 'UTA', 'BLAZERS': 'POR', 'PISTONS': 'DET',
    'HORNETS': 'CHA', 'WIZARDS': 'WAS', 'PHO': 'PHX', 'BRK': 'BKN'
}


def clean_player_key(name: Any) -> str:
    """Normalizes player names (strips accents, periods, hyphens, Jr./Sr./III suffixes, and extra spaces)."""
    s = ''.join(
        c for c in unicodedata.normalize('NFD', str(name))
        if unicodedata.category(c) != 'Mn'
    ).lower().strip()
    s = re.sub(r"[\.'\-]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_team_code(team_raw: Any, default: str = "") -> str:
    if pd.isna(team_raw) or not str(team_raw).strip():
        return default
    t = str(team_raw).strip().upper().replace("@", "").replace("VS.", "").replace("VS", "").strip()
    if t in VALID_NBA_TEAMS:
        return t
    if t in TEAM_ALIASES:
        return TEAM_ALIASES[t]
    return default


def ensure_player_registry() -> pd.DataFrame:
    """Ensures data/lines/player_registry.csv exists and contains at least the 60-player pool."""
    active_reg = dict(BUILTIN_PLAYER_REGISTRY)
    if 'DEFAULT_PLAYER_REGISTRY' in globals() and isinstance(globals()['DEFAULT_PLAYER_REGISTRY'], dict):
        active_reg.update(globals()['DEFAULT_PLAYER_REGISTRY'])

    base_rows = [
        {
            "player_name": name,
            "player_id": int(pid),
            "team": BUILTIN_PLAYER_TEAMS.get(int(pid), "")
        }
        for pid, name in active_reg.items()
    ]
    df_base = pd.DataFrame(base_rows)

    if REG.exists():
        try:
            df_existing = pd.read_csv(REG)
            if not df_existing.empty and {"player_name", "player_id"}.issubset(df_existing.columns):
                if "team" not in df_existing.columns:
                    df_existing["team"] = df_existing["player_id"].map(
                        lambda x: BUILTIN_PLAYER_TEAMS.get(int(float(x)), "") if pd.notna(x) else ""
                    )
                df_combined = pd.concat([df_base, df_existing], ignore_index=True)
                df_combined["player_id"] = pd.to_numeric(df_combined["player_id"], errors="coerce")
                df_combined = df_combined.dropna(subset=["player_id"]).copy()
                df_combined["player_id"] = df_combined["player_id"].astype(int)
                df_combined = df_combined.drop_duplicates(subset=["player_id"], keep="last").reset_index(drop=True)
                df_combined.to_csv(REG, index=False)
                return df_combined
        except Exception:
            pass

    df_base.to_csv(REG, index=False)
    print(f"Player registry initialized at {REG} ({len(df_base)} players).")
    return df_base


ensure_player_registry()


# %% [Cell 2] Fuzzy Player Matching, Screenshot Vision/OCR Extractor & Line Archiver
def resolve_player_from_registry(raw_name: str, reg_df: Optional[pd.DataFrame] = None) -> Tuple[int, str, str]:
    """
    Resolves a raw or abbreviated player name (e.g., 'S. Gilgeous-Alexander',
    'Nikola Jokić') to (player_id, canonical_name, default_team).
    """
    if reg_df is None:
        reg_df = ensure_player_registry()

    target_clean = clean_player_key(raw_name)
    if not target_clean:
        raise ValueError(f"Empty player name: '{raw_name}'")

    reg_df = reg_df.copy()
    reg_df["_clean"] = reg_df["player_name"].apply(clean_player_key)

    # 1. Exact cleaned match
    exact = reg_df[reg_df["_clean"] == target_clean]
    if not exact.empty:
        r = exact.iloc[0]
        pid = int(r["player_id"])
        return pid, str(r["player_name"]), str(r.get("team", BUILTIN_PLAYER_TEAMS.get(pid, "")))

    # 2. First initial + last name match (e.g., "S. Gilgeous-Alexander" or "N Jokic")
    parts = target_clean.split()
    if len(parts) >= 2 and len(parts[0]) == 1:
        first_init = parts[0]
        last_part = " ".join(parts[1:])
        init_matches = reg_df[
            reg_df["_clean"].apply(
                lambda x: x.startswith(first_init) and x.endswith(last_part)
            )
        ]
        if len(init_matches) == 1:
            r = init_matches.iloc[0]
            pid = int(r["player_id"])
            return pid, str(r["player_name"]), str(r.get("team", BUILTIN_PLAYER_TEAMS.get(pid, "")))

    # 3. Substring / partial match in registry
    partial = reg_df[reg_df["_clean"].apply(lambda x: target_clean in x or x in target_clean)]
    if len(partial) == 1:
        r = partial.iloc[0]
        pid = int(r["player_id"])
        return pid, str(r["player_name"]), str(r.get("team", BUILTIN_PLAYER_TEAMS.get(pid, "")))

    # 4. Fallback to nba_api static players if installed
    try:
        from nba_api.stats.static import players as nba_players
        all_p = nba_players.get_players()
        exact_api = [p for p in all_p if clean_player_key(p["full_name"]) == target_clean]
        if exact_api:
            pid = int(exact_api[0]["id"])
            cname = str(exact_api[0]["full_name"])
            t_code = BUILTIN_PLAYER_TEAMS.get(pid, "")
            new_row = pd.DataFrame([{"player_name": cname, "player_id": pid, "team": t_code}])
            pd.concat([reg_df.drop(columns=["_clean"]), new_row], ignore_index=True).drop_duplicates(
                subset=["player_id"], keep="last"
            ).to_csv(REG, index=False)
            return pid, cname, t_code
    except Exception:
        pass

    raise ValueError(f"Player '{raw_name}' not found in registry.")


def parse_raw_lines_text(raw_text: str, default_over_odds: int = -110, default_under_odds: int = -110) -> List[Dict[str, Any]]:
    """
    Parses structured or unstructured text into standardized daily prop dicts:
      1. JSON array output (from Gemini Vision)
      2. 6-column CSV: Player Name,TEAM,OPP,Line,OverOdds,UnderOdds
      3. Extended CSV: Player Name,TEAM,OPP,IsHome,IsB2B,Spread,Line,OverOdds,UnderOdds
      4. 4-column shorthand: Player Name,OPP,Line,OverOdds
      5. Raw OCR / Live-Text sportsbook lines (e.g. 'Shai Gilgeous-Alexander OKC vs DEN 31.5 -115 -105')
    """
    text = (raw_text or "").strip()
    if not text:
        return []

    text_clean = re.sub(r"^```(?:json|csv|text)?\s*", "", text, flags=re.IGNORECASE)
    text_clean = re.sub(r"\s*```$", "", text_clean).strip()

    reg_df = ensure_player_registry()
    parsed_rows: List[Dict[str, Any]] = []

    # Case 1: JSON payload
    if text_clean.startswith("[") or text_clean.startswith("{"):
        try:
            payload = json.loads(text_clean)
            if isinstance(payload, dict):
                payload = payload.get("lines") or payload.get("props") or payload.get("data") or [payload]
            for item in payload:
                if not isinstance(item, dict):
                    continue
                p_raw = item.get("player_name") or item.get("player") or item.get("name")
                if not p_raw:
                    continue
                try:
                    pid, cname, def_team = resolve_player_from_registry(str(p_raw), reg_df)
                except Exception:
                    cname, def_team = str(p_raw).strip(), ""
                    pid = item.get("player_id")
                team = normalize_team_code(item.get("team") or item.get("player_team"), default=def_team)
                opp_raw = str(item.get("opponent") or item.get("opp") or "")
                is_home = item.get("is_home")
                if is_home is None:
                    is_home = 0 if "@" in opp_raw else 1
                opp = normalize_team_code(opp_raw, default="")
                line_val = float(item.get("line") if item.get("line") is not None else item.get("prop_line", 0.0))
                o_odds = int(item.get("over_odds", default_over_odds))
                u_odds = int(item.get("under_odds", default_under_odds))
                if line_val > 0:
                    parsed_rows.append({
                        "player_name": cname,
                        "player_id": pid,
                        "team": team,
                        "opponent": opp,
                        "is_home": int(is_home),
                        "is_b2b": int(item.get("is_b2b", 0)),
                        "vegas_spread": float(item["vegas_spread"]) if item.get("vegas_spread") not in (None, "", "None") else np.nan,
                        "line": line_val,
                        "over_odds": o_odds,
                        "under_odds": u_odds,
                    })
            if parsed_rows:
                return parsed_rows
        except Exception:
            pass

    # Case 2: Line-by-line CSV or OCR text
    for raw_line in text_clean.splitlines():
        line_str = raw_line.strip()
        if not line_str or line_str.startswith("#"):
            continue
        lower_l = line_str.lower()
        if "player_name" in lower_l and ("over_odds" in lower_l or "line" in lower_l):
            continue

        parts = [p.strip() for p in line_str.split(",")]
        if len(parts) >= 4:
            try:
                p_raw = parts[0]
                try:
                    pid, cname, def_team = resolve_player_from_registry(p_raw, reg_df)
                except Exception:
                    pid, cname, def_team = np.nan, p_raw, ""

                if len(parts) == 4:
                    opp_raw = parts[1]
                    is_home = 0 if "@" in opp_raw else 1
                    opp = normalize_team_code(opp_raw)
                    team = def_team
                    line_val = float(parts[2])
                    o_odds = int(parts[3])
                    u_odds = default_under_odds
                    is_b2b, spread_val = 0, np.nan
                elif len(parts) == 6:
                    team = normalize_team_code(parts[1], default=def_team)
                    opp_raw = parts[2]
                    is_home = 0 if "@" in opp_raw else 1
                    opp = normalize_team_code(opp_raw)
                    line_val = float(parts[3])
                    o_odds = int(parts[4])
                    u_odds = int(parts[5])
                    is_b2b, spread_val = 0, np.nan
                elif len(parts) >= 8:
                    team = normalize_team_code(parts[1], default=def_team)
                    opp = normalize_team_code(parts[2])
                    is_home = int(float(parts[3])) if parts[3] else 1
                    is_b2b = int(float(parts[4])) if parts[4] else 0
                    if len(parts) >= 9:
                        spread_val = float(parts[5]) if parts[5] not in ("", "None", "nan", "NaN") else np.nan
                        line_val = float(parts[6])
                        o_odds = int(parts[7])
                        u_odds = int(parts[8])
                    else:
                        spread_val = np.nan
                        line_val = float(parts[5])
                        o_odds = int(parts[6])
                        u_odds = int(parts[7])
                else:
                    continue

                parsed_rows.append({
                    "player_name": cname,
                    "player_id": pid,
                    "team": team,
                    "opponent": opp,
                    "is_home": int(is_home),
                    "is_b2b": int(is_b2b),
                    "vegas_spread": spread_val,
                    "line": line_val,
                    "over_odds": o_odds,
                    "under_odds": u_odds,
                })
                continue
            except Exception:
                pass

        # Case 3: Unstructured OCR / Live-Text row (e.g. "Shai Gilgeous-Alexander OKC vs DEN 31.5 -115 -105")
        line_match = re.search(r"\b(\d{1,2}\.5|\d{2}\.0)\b", line_str)
        if not line_match:
            continue
        prop_line_val = float(line_match.group(1))
        if not (3.0 <= prop_line_val <= 60.0):
            continue

        odds_matches = re.findall(r"(?<![\d\.])([+-]\d{3})(?!\d)", line_str)
        o_odds = int(odds_matches[0]) if len(odds_matches) >= 1 else default_over_odds
        u_odds = int(odds_matches[1]) if len(odds_matches) >= 2 else default_under_odds

        prefix = line_str[:line_match.start()].strip()
        is_home = 0 if ("@" in prefix or " at " in prefix.lower()) else 1

        tokens = re.split(r"[\s\(\)\|/]+", prefix)
        found_teams = [normalize_team_code(tok) for tok in tokens if normalize_team_code(tok)]
        name_tokens = [
            tok for tok in tokens
            if not normalize_team_code(tok) and tok.lower() not in ("vs", "vs.", "@", "at", "o", "u", "over", "under", "pts", "points")
        ]
        candidate_name = " ".join(name_tokens).strip()
        if not candidate_name:
            continue

        try:
            pid, cname, def_team = resolve_player_from_registry(candidate_name, reg_df)
        except Exception:
            continue

        if len(found_teams) >= 2:
            team_code, opp_code = found_teams[0], found_teams[1]
        elif len(found_teams) == 1:
            team_code = def_team
            opp_code = found_teams[0] if found_teams[0] != def_team else ""
        else:
            team_code, opp_code = def_team, ""

        parsed_rows.append({
            "player_name": cname,
            "player_id": pid,
            "team": team_code,
            "opponent": opp_code,
            "is_home": int(is_home),
            "is_b2b": 0,
            "vegas_spread": np.nan,
            "line": prop_line_val,
            "over_odds": o_odds,
            "under_odds": u_odds,
        })

    return parsed_rows


def _load_image_bytes(image_source: Union[str, Path, bytes, Dict[str, Any]]) -> Tuple[bytes, str]:
    """Normalizes a file path, raw bytes, or ipywidgets FileUpload item into (bytes, mime_type)."""
    if isinstance(image_source, (str, Path)):
        p = Path(image_source)
        ext = p.suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
        return p.read_bytes(), mime
    if isinstance(image_source, bytes):
        return image_source, "image/png"
    if isinstance(image_source, dict):
        content = image_source.get("content")
        if isinstance(content, memoryview):
            content = content.tobytes()
        elif isinstance(content, bytes):
            pass
        else:
            content = bytes(content)
        name = str(image_source.get("name", "screenshot.png")).lower()
        mime = "image/jpeg" if name.endswith((".jpg", ".jpeg")) else "image/png"
        return content, mime
    raise TypeError(f"Unsupported image source type: {type(image_source)}")


VISION_EXTRACTION_PROMPT = """
Extract all NBA player points prop lines visible in this sportsbook screenshot.
Return ONLY a valid JSON array of objects with these exact keys:
[
  {
    "player_name": "Full NBA Player Name (e.g. Shai Gilgeous-Alexander)",
    "team": "3-letter NBA team code (e.g. OKC) or empty string if unknown",
    "opponent": "3-letter NBA opponent team code (e.g. DEN) or empty string if unknown",
    "is_home": 1 if playing at home ('vs') or 0 if away ('@'),
    "line": 31.5,
    "over_odds": -115,
    "under_odds": -105
  }
]
If Over or Under American odds are not shown for a line, use -110.
""".strip()


def extract_lines_from_screenshot(
    image_sources: Union[str, Path, bytes, List[Any], Tuple[Any, ...]],
    api_key: Optional[str] = None,
    provider: str = "auto",
    default_opponent: str = ""
) -> List[Dict[str, Any]]:
    """
    Extracts daily NBA player prop lines from one or more screenshots using:
      1. Google Gemini Vision (`google-genai`) if GEMINI_API_KEY / GOOGLE_API_KEY is available
      2. OpenAI Vision (`openai` gpt-4o-mini) if OPENAI_API_KEY is available
      3. Local OCR fallback (`easyocr` or `pytesseract`) + `parse_raw_lines_text`
    """
    if not isinstance(image_sources, (list, tuple)):
        image_sources = [image_sources]

    gemini_key = (
        api_key if (api_key and not str(api_key).startswith("sk-"))
        else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    )
    openai_key = (
        api_key if (api_key and str(api_key).startswith("sk-"))
        else os.environ.get("OPENAI_API_KEY")
    )

    all_extracted: List[Dict[str, Any]] = []

    for src in image_sources:
        img_bytes, mime_type = _load_image_bytes(src)
        rows_for_img: List[Dict[str, Any]] = []

        # 1. Try Gemini Vision API
        if provider in ("auto", "gemini") and gemini_key:
            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=gemini_key)
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                        VISION_EXTRACTION_PROMPT,
                    ],
                    config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
                )
                rows_for_img = parse_raw_lines_text(resp.text)
            except Exception:
                try:
                    import google.generativeai as genai_legacy
                    genai_legacy.configure(api_key=gemini_key)
                    model_v = genai_legacy.GenerativeModel("gemini-2.5-flash")
                    resp = model_v.generate_content([
                        {"mime_type": mime_type, "data": img_bytes},
                        VISION_EXTRACTION_PROMPT
                    ])
                    rows_for_img = parse_raw_lines_text(resp.text)
                except Exception as e_gem:
                    print(f"[Vision Notice] Gemini extraction skipped/failed: {e_gem}")

        # 2. Try OpenAI Vision API
        if not rows_for_img and provider in ("auto", "openai") and openai_key:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=openai_key)
                b64_img = base64.b64encode(img_bytes).decode("utf-8")
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0.0,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": VISION_EXTRACTION_PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}}
                        ]
                    }]
                )
                rows_for_img = parse_raw_lines_text(resp.choices[0].message.content)
            except Exception as e_oai:
                print(f"[Vision Notice] OpenAI extraction skipped/failed: {e_oai}")

        # 3. Try Local OCR Fallback (EasyOCR or PyTesseract)
        if not rows_for_img:
            ocr_text = ""
            try:
                import easyocr
                reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                ocr_lines = reader.readtext(img_bytes, detail=0, paragraph=True)
                ocr_text = "\n".join(ocr_lines)
            except Exception:
                try:
                    from PIL import Image
                    import pytesseract
                    img_pil = Image.open(io.BytesIO(img_bytes))
                    ocr_text = pytesseract.image_to_string(img_pil)
                except Exception:
                    pass
            if ocr_text:
                rows_for_img = parse_raw_lines_text(ocr_text)

        for r in rows_for_img:
            if not r.get("opponent") and default_opponent:
                r["opponent"] = normalize_team_code(default_opponent)
            all_extracted.append(r)

    return all_extracted


def rows_to_csv_text(rows: List[Dict[str, Any]]) -> str:
    """Formats extracted prop dicts into clean CSV lines for the widget preview."""
    lines = []
    for r in rows:
        opp_str = str(r.get("opponent", "")).upper()
        if int(r.get("is_home", 1)) == 0 and opp_str and not opp_str.startswith("@"):
            opp_display = f"@{opp_str}"
        else:
            opp_display = opp_str
        lines.append(
            f"{r['player_name']},{r.get('team', '')},{opp_display},"
            f"{float(r['line']):.1f},{int(r.get('over_odds', -110))},{int(r.get('under_odds', -110))}"
        )
    return "\n".join(lines)


def sync_closing_lines_to_bet_tracker(df_close: pd.DataFrame, tracker_filepath: str = "bet_tracker.csv") -> int:
    """
    When a 'close' snapshot is ingested, automatically updates CLOSING_LINE,
    CLOSING_OVER_ODDS, and CLOSING_UNDER_ODDS in bet_tracker.csv if present.
    """
    tracker_path = Path(tracker_filepath)
    if not tracker_path.exists() or df_close.empty:
        return 0

    df_tracker = pd.read_csv(tracker_path)
    if df_tracker.empty or "PLAYER_ID" not in df_tracker.columns:
        return 0

    updated_count = 0
    for _, crow in df_close.iterrows():
        pid_str = str(int(float(crow["player_id"])))
        gdate_str = str(pd.Timestamp(crow["game_date"]).date())
        book_str = str(crow.get("book", "")).strip().upper()

        mask = (
            (df_tracker["PLAYER_ID"].astype(str).str.replace(r"\.0$", "", regex=True) == pid_str)
            & (df_tracker["GAME_DATE"].astype(str) == gdate_str)
        )
        if book_str and "BOOK" in df_tracker.columns:
            book_mask = mask & (df_tracker["BOOK"].astype(str).str.upper() == book_str)
            if book_mask.any():
                mask = book_mask

        if mask.any():
            df_tracker.loc[mask, "CLOSING_LINE"] = float(crow["line"])
            df_tracker.loc[mask, "CLOSING_OVER_ODDS"] = float(crow["over_odds"])
            df_tracker.loc[mask, "CLOSING_UNDER_ODDS"] = float(crow["under_odds"])
            updated_count += int(mask.sum())

    if updated_count > 0:
        df_tracker.to_csv(tracker_path, index=False)
        print(f"Synced {updated_count} closing line(s) to {tracker_filepath}.")
    return updated_count


def ingest_lines(
    today_csv: Union[str, Path] = TODAY_CSV,
    game_date: Optional[str] = None,
    book: str = "draftkings",
    snapshot_type: str = "pre_tip",
    rows_override: Optional[List[Dict[str, Any]]] = None
) -> pd.DataFrame:
    """
    Validates, resolves player IDs, writes `data/lines/lines_today.csv` (for pre-tip slates),
    and appends/deduplicates into `data/lines/lines_log.csv`.
    """
    reg_df = ensure_player_registry()
    if rows_override is not None:
        df = pd.DataFrame(rows_override)
    else:
        df = pd.read_csv(today_csv)

    if df.empty:
        raise ValueError("No prop lines found to ingest.")

    resolved_ids, resolved_names, resolved_teams, resolved_opps, resolved_home = [], [], [], [], []
    missing_names = []

    for _, row in df.iterrows():
        raw_name = str(row.get("player_name", "")).strip()
        try:
            pid, cname, def_team = resolve_player_from_registry(raw_name, reg_df)
            resolved_ids.append(int(pid))
            resolved_names.append(cname)
        except Exception:
            missing_names.append(raw_name)
            resolved_ids.append(np.nan)
            resolved_names.append(raw_name)
            def_team = ""

        row_team = normalize_team_code(row.get("team", ""), default=def_team)
        raw_opp = str(row.get("opponent", "")).strip()
        is_h = row.get("is_home")
        if pd.isna(is_h) or is_h is None or str(is_h).strip() == "":
            is_h = 0 if "@" in raw_opp else 1
        opp_clean = normalize_team_code(raw_opp)

        resolved_teams.append(row_team)
        resolved_opps.append(opp_clean)
        resolved_home.append(int(is_h))

    if missing_names:
        raise ValueError(f"Names not found in registry: {missing_names}")

    df["player_name"] = resolved_names
    df["player_id"] = resolved_ids
    df["team"] = resolved_teams
    df["opponent"] = resolved_opps
    df["is_home"] = resolved_home
    if "is_b2b" not in df.columns:
        df["is_b2b"] = 0
    if "vegas_spread" not in df.columns:
        df["vegas_spread"] = np.nan

    df["line"] = pd.to_numeric(df["line"], errors="raise").astype(float)
    df["over_odds"] = pd.to_numeric(df["over_odds"], errors="raise").astype(int)
    df["under_odds"] = pd.to_numeric(df["under_odds"], errors="raise").astype(int)

    assert df["line"].between(3.0, 60.0).all(), "Suspicious line value detected (must be between 3 and 60)."
    assert df[["over_odds", "under_odds"]].abs().ge(100).all().all(), "Odds must be valid American format (<= -100 or >= +100)."

    target_date = pd.to_datetime(game_date or datetime.now().date()).normalize()
    df["game_date"] = target_date
    df["book"] = str(book).strip().lower()
    df["snapshot_type"] = str(snapshot_type).strip().lower()
    df["snapshot_time_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Save active pre-tip slate to lines_today.csv so Untitled-1.py reads it automatically when run
    if str(snapshot_type).strip().lower() != "close":
        df.to_csv(today_csv, index=False)

    if LOG.exists():
        old = pd.read_csv(LOG, parse_dates=["game_date"])
        out = pd.concat([old, df], ignore_index=True)
        out = out.drop_duplicates(
            subset=["game_date", "player_id", "book", "snapshot_type"], keep="last"
        ).reset_index(drop=True)
    else:
        out = df.copy()

    out.to_csv(LOG, index=False)
    print(f"Logged {len(df)} line(s) to {today_csv}. Master archive ({LOG}) now has {len(out)} rows.")

    if str(snapshot_type).strip().lower() == "close":
        sync_closing_lines_to_bet_tracker(df)

    return df


def attach_outcomes(game_logs: pd.DataFrame) -> pd.DataFrame:
    L = pd.read_csv(LOG, parse_dates=["game_date"])
    g = game_logs.copy()
    g.columns = [c.lower() for c in g.columns]
    g["game_date"] = pd.to_datetime(g["game_date"]).dt.normalize()
    g["player_id"] = pd.to_numeric(g["player_id"], errors="coerce").astype("Int64")
    out = L.merge(
        g[["game_date", "player_id", "pts", "min"]],
        on=["game_date", "player_id"],
        how="left"
    )
    out["result"] = out.apply(
        lambda r: None if pd.isna(r["pts"]) else
        ("push" if r["pts"] == r["line"] else
         ("over" if r["pts"] > r["line"] else "under")),
        axis=1
    )
    return out


# %% [Cell 3] Standalone Screenshot + Paste Logger Widget UI
try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    HAS_WIDGETS = True
except ImportError:
    HAS_WIDGETS = False

if HAS_WIDGETS:
    date_picker = widgets.DatePicker(description='Game Date:', value=datetime.now().date())
    book_dropdown = widgets.Dropdown(
        options=['draftkings', 'fanduel', 'betmgm', 'caesars', 'pinnacle'],
        value='draftkings',
        description='Book:'
    )
    snap_dropdown = widgets.Dropdown(
        options=['pre_tip', 'close'],
        value='pre_tip',
        description='Type:'
    )
    default_opp_input = widgets.Text(
        value='',
        placeholder='Optional default OPP (e.g. DEN) if screenshot omits opponent',
        description='Default OPP:',
        layout=widgets.Layout(width='420px')
    )
    api_key_input = widgets.Password(
        value='',
        placeholder='Optional Gemini / OpenAI API Key (or set GEMINI_API_KEY env var)',
        description='Vision Key:',
        layout=widgets.Layout(width='420px')
    )
    screenshot_uploader = widgets.FileUpload(
        accept='image/*',
        multiple=True,
        description='Screenshot(s):'
    )
    extract_btn = widgets.Button(
        description='1. Extract Screenshot -> Preview',
        button_style='info',
        layout=widgets.Layout(width='240px')
    )

    instructions = widgets.HTML(
        value=(
            "<b>Upload a Sportsbook Screenshot above OR paste rows below as:</b> "
            "<code>Player Name,TEAM,OPP,Line,OverOdds,UnderOdds</code> "
            "(also supports raw Live-Text / OCR copy-paste or JSON)"
        )
    )
    paste_area = widgets.Textarea(
        placeholder='Shai Gilgeous-Alexander,OKC,DEN,31.5,-115,-105\nNikola Jokic,DEN,@OKC,26.5,-110,-110',
        description='Lines Preview:',
        layout=widgets.Layout(width='100%', height='160px')
    )

    submit_btn = widgets.Button(
        description='2. Ingest & Save Slate',
        button_style='success',
        layout=widgets.Layout(width='240px')
    )
    output_box = widgets.Output()

    def _extract_uploaded_files(upload_val: Any) -> List[Dict[str, Any]]:
        if not upload_val:
            return []
        if isinstance(upload_val, dict):
            return list(upload_val.values())
        return list(upload_val)

    def on_extract_screenshot(b):
        with output_box:
            clear_output()
            uploaded_items = _extract_uploaded_files(screenshot_uploader.value)
            if not uploaded_items:
                print("Please select one or more screenshot image files using the 'Screenshot(s)' button first.")
                return

            saved_paths = []
            for idx, item in enumerate(uploaded_items):
                img_bytes, _ = _load_image_bytes(item)
                fname = item.get("name", f"screenshot_{idx + 1}.png") if isinstance(item, dict) else f"screenshot_{idx + 1}.png"
                save_path = SCREENSHOTS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{fname}"
                save_path.write_bytes(img_bytes)
                saved_paths.append(save_path)

            print(f"Processing {len(saved_paths)} screenshot(s)...")
            rows = extract_lines_from_screenshot(
                saved_paths,
                api_key=api_key_input.value.strip() or None,
                default_opponent=default_opp_input.value.strip()
            )
            if not rows:
                print(
                    "Could not automatically extract lines from the image(s). "
                    "Ensure GEMINI_API_KEY / OPENAI_API_KEY is set (or entered in Vision Key), "
                    "or copy-paste the screenshot text into the preview box."
                )
                return

            csv_preview = rows_to_csv_text(rows)
            paste_area.value = csv_preview
            print(f"Extracted {len(rows)} prop line(s) into the preview box! Review and click '2. Ingest & Save Slate'.")

    def on_submit(b):
        with output_box:
            clear_output()
            raw_text = paste_area.value.strip()

            # If paste_area is empty but screenshots were uploaded, extract them automatically
            if not raw_text and screenshot_uploader.value:
                on_extract_screenshot(None)
                raw_text = paste_area.value.strip()

            if not raw_text:
                print("Error: Paste area is empty and no screenshot was extracted.")
                return

            rows = parse_raw_lines_text(raw_text)
            if not rows:
                print("Error: Could not parse rows. Check format (Player Name,TEAM,OPP,Line,OverOdds,UnderOdds).")
                return

            for r in rows:
                if not r.get("opponent") and default_opp_input.value.strip():
                    r["opponent"] = normalize_team_code(default_opp_input.value.strip())

            try:
                ingest_lines(
                    today_csv=TODAY_CSV,
                    game_date=str(date_picker.value),
                    book=book_dropdown.value,
                    snapshot_type=snap_dropdown.value,
                    rows_override=rows
                )
                print("Saved to data/lines/lines_today.csv and data/lines/lines_log.csv (ready for Untitled-1.py).")
            except Exception as e:
                print(f"Failed: {e}")

    extract_btn.on_click(on_extract_screenshot)
    submit_btn.on_click(on_submit)

    display(widgets.VBox([
        widgets.HBox([date_picker, book_dropdown, snap_dropdown]),
        widgets.HBox([default_opp_input, api_key_input]),
        widgets.HBox([screenshot_uploader, extract_btn, submit_btn]),
        instructions,
        paste_area,
        output_box
    ]))
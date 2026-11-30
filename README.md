# Helsingin vaalipiirin eduskuntavaalit 2023 – Arvokartta

Interaktiivinen poliittinen nelikenttä ja vaalikoneanalyysi **Ylen vuoden 2023 eduskuntavaalikoneen** Helsingin vaalipiirin aineistosta (260 ehdokasta, 30 väittämää ja avoimet perustelut).

- **Julkinen versio (Firebase Hosting):** https://helsinki-arvokartta-2023.web.app

## Ominaisuudet
- **Poliittinen nelikenttä:** Talousakseli (`-1` vasemmisto … `+1` oikeisto) ja arvoakseli (`-1` liberaali / GAL … `+1` konservatiivi / TAN).
- **Numeerinen vs. laadullinen vertailu:** Yhdistää 1–5 Likert-numerovastaukset ja avoimien perusteluiden laadullisen analyysin säädettävällä painokertoimella (`α`) sekä näyttää siirtymävektorit (`Numeerinen → Laadullinen`).
- **Puolueiden painopisteet, luottamusellipsit ja yhteenvetotaulukko.**
- **Ehdokaskortti:** Profiili, koordinaattivertailu, keskeiset teemat ja suorat lainaukset avoimista perusteluista.

## Käyttöönotto paikallisesti

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Dataputken ajaminen (Yle API → Parquet → staattinen web-paketti)
```bash
.venv/bin/python src/01_ingest_yle_api.py
.venv/bin/python src/02_external_enrich.py
.venv/bin/python src/03_qualitative_llm.py
.venv/bin/python src/04_coordinates.py
.venv/bin/python src/05_export_web.py
```

### Paikallinen Streamlit-versio ja testit
```bash
.venv/bin/pytest -v
.venv/bin/streamlit run src/app.py
```

### Julkaisu Firebase Hostingiin
```bash
.venv/bin/python src/05_export_web.py
npx -y firebase-tools@latest deploy --only hosting
```

## Aineistolähde
Yle Vaalikone – Eduskuntavaalit 2023 (Helsingin vaalipiiri, julkinen rajapinta).

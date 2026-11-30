# SPEC.md: Helsingin vaalipiirin vaalikoneanalyysi ja poliittinen nelikenttä

## 1. Projektin tavoite (Objective)
Rakennetaan modulaarinen Python-pohjainen data- ja analyysisovellus, joka:
1. Hakee Ylen vaalikoneen julkisesta JSON-rajapinnasta **Helsingin vaalipiirin (`constituency_id = 1`)** ehdokkaat, kysymykset, numeeriset vastaukset, avoimet tekstiperustelut sekä taustatiedot.
2. Rikastaa ja analysoi ehdokkaiden avoimia perusteluita laadullisesti kielimallin (Gemini API / Structured Outputs) avulla.
3. Laskee jokaiselle ehdokkaalle sijainnin Ylen käyttämässä **poliittisessa koordinaatistossa (arvokartta / nelikenttä)** sekä numeeristen vastausten että laadullisen tekstianalyysin perusteella.
4. Tuottaa interaktiivisen selaimessa toimivan visualisoinnin (Streamlit + Plotly), jossa ehdokkaita voi tarkastella nelikentässä ja vertailla kvantitatiivisen sekä kvalitatiivisen sijoittumisen eroja.

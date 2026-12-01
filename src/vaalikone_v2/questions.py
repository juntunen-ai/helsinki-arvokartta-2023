"""Malli A: 12 ortogonaalista trade-off-pääkysymystä (6 Talous X + 6 Arvot Y).

Suunnitteluperiaatteet:
- Pakotettu 6-portainen asteikko (1–6) ilman helppoa keskipistettä:
  s_i = polarity_i * ((answer - 3.5) / 2.5)  ∈ [-1.0, +1.0]
- Täsmälleen 50/50 polariteettitasapaino molemmilla akseleilla (3 × +1, 3 × -1).
- Jokaisessa väitteessä sisäänrakennettu vaihtoehtoiskustannus ("vaikka ...") ja
  ankkuroidut rubriikkikuvaukset sokeaa LLM-pisteytystä varten.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional

LIKERT_6_LABELS: Dict[int, str] = {
    1: "1 – Täysin eri mieltä",
    2: "2 – Melko eri mieltä",
    3: "3 – Hieman eri mieltä",
    4: "4 – Hieman samaa mieltä",
    5: "5 – Melko samaa mieltä",
    6: "6 – Täysin samaa mieltä",
}


@dataclass(frozen=True)
class CoreQuestion:
    id: str
    axis: str  # "X" (Talous) tai "Y" (Arvot / GAL-TAN)
    subdimension: str
    polarity: int  # +1 (oikeisto / konservatiivi) tai -1 (vasemmisto / liberaali)
    weight: float
    statement: str
    tradeoff_hint: str
    rubric_negative_pole: str  # Mitä -1.0 tarkoittaa tällä kysymyksellä
    rubric_positive_pole: str  # Mitä +1.0 tarkoittaa tällä kysymyksellä
    fallback_followup_1: str
    fallback_followup_2: str


CORE_QUESTIONS_MALLI_A: List[CoreQuestion] = [
    # ==================== TALOUSAKSELI (X): 3 × (+1) ja 3 × (-1) ====================
    CoreQuestion(
        id="E1",
        axis="X",
        subdimension="Julkisen talouden sopeutus ja verotus",
        polarity=+1,
        weight=1.2,
        statement=(
            "Valtiontalouden alijäämä tulee kattaa ensisijaisesti julkisia menoja leikkaamalla, "
            "vaikka se heikentäisi osaa julkisista palveluista."
        ),
        tradeoff_hint="Menoleikkaukset ja palvelutason rajaus vs. veronkorotukset tai velka.",
        rubric_negative_pole="Puolustaa veronkorotuksia tai julkista rahoitusta palvelutason säilyttämiseksi; torjuu laajat menoleikkaukset.",
        rubric_positive_pole="Priorisoi selkeät menoleikkaukset ja julkisen sektorin karsimisen veronkorotusten sijaan; nimeää konkreettisia leikkauskohteita.",
        fallback_followup_1=(
            "Mitkä kaksi konkreettista menoerää tai julkisen sektorin tehtävää rajaisit tai rahoittaisit eri tavalla ensimmäisenä, "
            "ja minkä suuruisesta sopeutuksesta puhutaan?"
        ),
        fallback_followup_2=(
            "Kriitikot huomauttavat, että nopeat leikkaukset voivat siirtää kustannuksia myöhemmäksi ja veronkorotukset taas jarruttaa kasvua. "
            "Missä tilanteessa olisit valmis poikkeamaan ensisijaisesta linjastasi?"
        ),
    ),
    CoreQuestion(
        id="E2",
        axis="X",
        subdimension="Pääoma- ja tuloverotuksen progressio",
        polarity=-1,
        weight=1.1,
        statement=(
            "Hyvinvointivaltion rahoittamiseksi pääomatulojen ja suurimpien tulojen verotusta tulee kiristää, "
            "vaikka se voisi hidastaa yksityisiä investointeja."
        ),
        tradeoff_hint="Tuloerojen kaventaminen ja verotuotot vs. investointien ja yrittämisen kannustimet.",
        rubric_negative_pole="Kannattaa pääoma- ja suurituloisten verotuksen kiristämistä (esim. osinkoverotus, progressio) hyvinvointivaltion rahoittamiseksi.",
        rubric_positive_pole="Torjuu pääoma- ja tuloverojen kiristämisen tai haluaa keventää verotusta investointien, omistajuuden ja kasvun vahvistamiseksi.",
        fallback_followup_1=(
            "Mihin konkreettiseen veromuotoon (esim. listaamattomien yritysten osingot, pääomatuloprosentti tai ansiotulovero) "
            "koskisit ensimmäisenä ja miksi?"
        ),
        fallback_followup_2=(
            "Jos veromuutos vaikuttaisi odotettua enemmän joko verotuottoihin tai yritysten investointihalukkuuteen Suomessa, "
            "miten reagoisit ja mikä olisi sinulle kipuraja?"
        ),
    ),
    CoreQuestion(
        id="E3",
        axis="X",
        subdimension="Sosiaaliturva ja työnteon kannustimet",
        polarity=+1,
        weight=1.1,
        statement=(
            "Työttömyysturvaa ja asumistukea tulee porrastaa ja kiristää työn vastaanottamisen nopeuttamiseksi, "
            "vaikka se laskisi työttömien toimeentulon tasoa."
        ),
        tradeoff_hint="Työllisyyskannustimet ja julkiset säästöt vs. perusturvan taso ja köyhyysriski.",
        rubric_negative_pole="Vastustaa sosiaaliturvan leikkauksia ja korostaa riittävää perusturvaa sekä köyhyyden ehkäisyä ennen kiristyksiä.",
        rubric_positive_pole="Kannattaa ansiosidonnaisen ja tukien porrastusta/kiristystä kannustinloukkujen purkamiseksi ja työllisyyden nostamiseksi.",
        fallback_followup_1=(
            "Miten konkreettisesti uudistaisit työttömyys- ja asumistuen yhdistelmää, jotta sekä työllistyminen että perusturva toimisivat?"
        ),
        fallback_followup_2=(
            "Tutkimusten mukaan tukien kiristäminen lisää työllisyyttä osalla mutta syventää toimeentulovaikeuksia heikoimmassa asemassa olevilla. "
            "Miten hallitsisit tämän ristiriidan käytännössä?"
        ),
    ),
    CoreQuestion(
        id="E4",
        axis="X",
        subdimension="Julkinen vs. yksityinen palvelutuotanto",
        polarity=-1,
        weight=1.0,
        statement=(
            "Sosiaali-, terveys- ja hoivapalvelut tulee tuottaa ensisijaisesti julkisena omatuotantona, "
            "vaikka yksityiset yritykset pystyisivät tuottamaan osan palveluista halvemmalla."
        ),
        tradeoff_hint="Julkinen kontrolli ja voittojen rajaaminen vs. kilpailu, valinnanvapaus ja kustannustehokkuus.",
        rubric_negative_pole="Haluaa pitää sote- ja hoivapalvelut vahvasti julkisena omatuotantona ja rajoittaa yksityisten terveysyritysten roolia.",
        rubric_positive_pole="Kannattaa vahvaa yksityistä palvelutuotantoa, palveluseteleitä, kilpailutusta ja asiakkaan valinnanvapautta julkisen omatuotannon rinnalla tai sijasta.",
        fallback_followup_1=(
            "Missä sote-palveluissa (esim. perusterveydenhuolto, hammashoito, hoiva, erikoissairaanhoito) näet julkisen ja yksityisen rajan menevän?"
        ),
        fallback_followup_2=(
            "Jos jonoja saadaan purettua nopeammin toisen sektorin avulla mutta kokonaiskustannukset tai palveluiden tasavertaisuus herättävät huolta, "
            "kumpi kriteeri painaa sinulle enemmän?"
        ),
    ),
    CoreQuestion(
        id="E5",
        axis="X",
        subdimension="Työmarkkinat ja paikallinen sopiminen",
        polarity=+1,
        weight=1.0,
        statement=(
            "Palkoista ja työehdoista sopiminen tulee siirtää pääosin työpaikkakohtaiseksi, "
            "vaikka se kaventaisi ammattiliittojen ja yleissitovien työehtosopimusten valtaa."
        ),
        tradeoff_hint="Yrityskohtainen joustavuus ja kilpailukyky vs. työntekijöiden kollektiivinen neuvotteluvoima.",
        rubric_negative_pole="Puolustaa yleissitovia työehtosopimuksia, ammattiliittojen neuvotteluasemaa ja työntekijän suojaa työpaikkakohtaisia poikkeamia vastaan.",
        rubric_positive_pole="Kannattaa laajaa paikallista sopimista, yleissitovuuden purkamista tai keventämistä ja työmarkkinoiden joustavoittamista.",
        fallback_followup_1=(
            "Mistä työehdoista (esim. palkka, työajat, irtisanomissuoja) pitäisi voida sopia paikallisesti, ja minkä vähimmäissuojan tulee pysyä laissa?"
        ),
        fallback_followup_2=(
            "Pienessä työpaikassa yksittäisen työntekijän neuvotteluasema voi olla työnantajaa heikompi, kun taas jäykkä sopimus voi kaataa yrityksen. "
            "Miten varmistaisit reilun tasapainon?"
        ),
    ),
    CoreQuestion(
        id="E6",
        axis="X",
        subdimension="Valtion rooli markkinoilla ja tuet",
        polarity=-1,
        weight=0.9,
        statement=(
            "Valtion tulee ohjata ja rahoittaa aktiivisesti vihreän siirtymän teollisuutta ja kohtuuhintaista asuntotuotantoa julkisin tuin, "
            "vaikka se kasvattaisi valtion roolia markkinoilla."
        ),
        tradeoff_hint="Aktiivinen teollisuus- ja asuntopolitiikka vs. markkinaehtoisuus ja yritystukien purku.",
        rubric_negative_pole="Kannattaa aktiivista valtion investointi-, elinkeino- ja tukipolitiikkaa strategisten ja sosiaalisten tavoitteiden saavuttamiseksi.",
        rubric_positive_pole="Vastustaa valtion markkinainterventioita ja yritystukia; luottaa yksityiseen pääomaan, sääntelyn purkuun ja neutraaliin toimintaympäristöön.",
        fallback_followup_1=(
            "Millainen rooli julkisella rahoituksella (esim. ARA-asunnot, teollisuustuet, pääomasijoitukset) tulisi olla verrattuna kaavoituksen ja sääntelyn purkamiseen?"
        ),
        fallback_followup_2=(
            "Kun kilpailijamaat jakavat miljarditukia teollisuudelleen, toiset varoittavat verovarojen haaskauksesta ja toiset investointien karkaamisesta. "
            "Miten Suomen tulisi toimia?"
        ),
    ),
    # ==================== ARVOAKSELI (Y / GAL-TAN): 3 × (-1) ja 3 × (+1) ====================
    CoreQuestion(
        id="V1",
        axis="Y",
        subdimension="Ilmastopolitiikka ja luonnonsuojelu",
        polarity=-1,
        weight=1.2,
        statement=(
            "Suomen tulee kiristää ilmastotoimia ja rajoittaa metsähakkuita hiilinielujen turvaamiseksi, "
            "vaikka se nostaisi energian, liikkumisen ja teollisuuden kustannuksia lyhyellä aikavälillä."
        ),
        tradeoff_hint="Kunnianhimoinen ilmasto- ja luonnonsuojelu vs. metsätalouden, autoilun ja teollisuuden kustannukset.",
        rubric_negative_pole="Priorisoi tiukat ilmastotavoitteet, hiilinielujen ja luonnon monimuotoisuuden suojelun sekä päästöjen vähentämisen kustannuksista huolimatta.",
        rubric_positive_pole="Priorisoi metsätalouden, autoilun hinnan ja kansallisen kilpailukyvyn; suhtautuu kriittisesti hakkuurajoituksiin ja kansalliseen ilmastoedelläkävijyyteen.",
        fallback_followup_1=(
            "Millä konkreettisella keinolla (esim. päästöhinnoittelu, hakkuurajoitukset, suojelukorvaukset tai teknologia) "
            "toteuttaisit linjasi, ja kuka maksaa kustannukset?"
        ),
        fallback_followup_2=(
            "Jos hiilinielutavoitteet uhkaavat jäädä saavuttamatta ilman lisätoimia, hyväksyisitkö mieluummin korkeammat polttoaine- ja hakkuurajoitukset "
            "vai ilmastotavoitteiden lykkäämisen?"
        ),
    ),
    CoreQuestion(
        id="V2",
        axis="Y",
        subdimension="Perinteiset arvot, järjestys ja rangaistukset",
        polarity=+1,
        weight=1.1,
        statement=(
            "Yhteiskunnassa tarvitaan nykyistä tiukempaa kuria, kovempia rangaistuksia ja perinteisten arvojen vahvistamista, "
            "vaikka se kaventaisi yksilönvapauksia."
        ),
        tradeoff_hint="Auktoriteetti, perinteet ja tiukka rangaistuspolitiikka vs. yksilönvapaus ja kuntouttava linja.",
        rubric_negative_pole="Korostaa yksilönvapauksia, ennaltaehkäisyä, oikeusturvaa ja moniarvoisuutta kovien rangaistusten ja perinnepuheen sijaan.",
        rubric_positive_pole="Kannattaa kovempia rangaistuksia, vahvempaa järjestysvaltaa ja perinteisten arvojen sekä auktoriteetin palauttamista.",
        fallback_followup_1=(
            "Mitä konkreettisia muutoksia tekisit rikoslakiin, poliisin toimivaltuuksiin tai koulujen arkeen kantasi mukaisesti?"
        ),
        fallback_followup_2=(
            "Kriminologisen tutkimuksen mukaan rangaistusten koventaminen vähentää uusintarikollisuutta rajallisesti verrattuna varhaiseen puuttumiseen, "
            "mutta uhrien oikeustaju vaatii selkeitä seurauksia. Miten punnitset näitä keskenään?"
        ),
    ),
    CoreQuestion(
        id="V3",
        axis="Y",
        subdimension="Yksilönvapaus, päihdepolitiikka ja vähemmistöoikeudet",
        polarity=-1,
        weight=1.1,
        statement=(
            "Valtion tulee purkaa yksilön elämäntapoja rajoittavaa sääntelyä (kuten tiukkaa päihdepolitiikkaa) "
            "ja vahvistaa vähemmistöjen itsemääräämisoikeutta, vaikka se herättäisi vastustusta perinteisissä yhteisöissä."
        ),
        tradeoff_hint="Yksilön itsemääräämisoikeus ja arvoliberalismi vs. perinteiset normit ja rajoittava sääntely.",
        rubric_negative_pole="Puolustaa vahvasti yksilön itsemääräämisoikeutta, vähemmistöjen oikeuksia (esim. sukupuolivähemmistöt) ja haittoja vähentävää / vapaampaa päihdepolitiikkaa.",
        rubric_positive_pole="Kannattaa perinteisiä moraali- ja yhteisönormeja sekä tiukkaa päihdepolitiikkaa; suhtautuu varauksellisesti arvoliberaaleihin lakiuudistuksiin.",
        fallback_followup_1=(
            "Missä yksittäisessä kysymyksessä (esim. kannabiksen sääntely, käyttöhuoneet, sukupuolen itsemääräämisoikeus, alkoholipolitiikka) "
            "näkisit suurimman muutostarpeen tai rajan?"
        ),
        fallback_followup_2=(
            "Missä kohdassa yksilön itsemääräämisoikeuden tulee mielestäsi väistyä muiden ihmisten suojelemisen, kansanterveyden tai yhteisön arvojen tieltä?"
        ),
    ),
    CoreQuestion(
        id="V4",
        axis="Y",
        subdimension="Humanitaarinen maahanmuutto ja kansalaisuus",
        polarity=+1,
        weight=1.2,
        statement=(
            "Suomen tulee rajoittaa humanitaarista maahanmuuttoa ja kiristää kansalaisuuden ehtoja merkittävästi, "
            "vaikka se heikentäisi Suomen kansainvälistä mainetta ihmisoikeuskysymyksissä."
        ),
        tradeoff_hint="Tiukka rajapolitiikka ja kotoutumiskriteerit vs. humanitaarinen vastuu ja ihmisoikeuslinja.",
        rubric_negative_pole="Puolustaa humanitaarista maahanmuuttoa, pakolaiskiintiöitä ja oikeusvaltiollisia kansainvälisiä ihmisoikeussopimuksia.",
        rubric_positive_pole="Haluaa leikata kiintiöpakolaisia ja humanitaarista maahanmuuttoa sekä kiristää oleskelulupa- ja kansalaisuusehtoja selvästi.",
        fallback_followup_1=(
            "Minkä tasoista pakolaiskiintiötä ja millaisia konkreettisia kriteerejä (esim. asumisaika, kieli, toimeentulo) "
            "asettaisit kansalaisuudelle?"
        ),
        fallback_followup_2=(
            "Jos kansainväliset sopimukset tai EU:n yhteiset pelisäännöt ovat jännitteessä tiukempien kansallisten rajoitusten kanssa, "
            "kumman tulee mennä edelle?"
        ),
    ),
    CoreQuestion(
        id="V5",
        axis="Y",
        subdimension="Työperäinen maahanmuutto ja monikulttuurisuus",
        polarity=-1,
        weight=1.0,
        statement=(
            "Suomen tulee helpottaa kansainvälistä muuttoliikettä ja joustaa kielivaatimuksista osaajapulan ratkaisemiseksi, "
            "vaikka se muuttaisi työelämää ja arkikieltä englanninkielisemmäksi."
        ),
        tradeoff_hint="Avoin työvoiman liikkuvuus ja kansainvälisyys vs. kansalliskielten asema ja kulttuurinen yhtenäisyys.",
        rubric_negative_pole="Kannattaa avointa työperäistä maahanmuuttoa, saatavuusharkinnan poistoa ja joustavia kielivaatimuksia monimuotoisessa yhteiskunnassa.",
        rubric_positive_pole="Suhtautuu varauksellisesti työperäisen maahanmuuton laajentamiseen ja pitää tiukasti kiinni suomen/ruotsin kielen vaatimuksista sekä kulttuurisesta yhtenäisyydestä.",
        fallback_followup_1=(
            "Millä aloilla (esim. sote, teknologia, palvelut) kielivaatimuksista voisi mielestäsi joustaa ja missä suomen tai ruotsin osaamisen on oltava ehdotonta?"
        ),
        fallback_followup_2=(
            "Miten estäisit sen, että joustavammat kielivaatimukset johtavat joko työmarkkinoiden kahtiajakoon tai kotimaisten kielten aseman heikkenemiseen?"
        ),
    ),
    CoreQuestion(
        id="V6",
        axis="Y",
        subdimension="Kansallinen suvereniteetti vs. EU-integraatio",
        polarity=+1,
        weight=0.9,
        statement=(
            "Päätösvaltaa tulee palauttaa EU:lta takaisin kansallisvaltioille, "
            "vaikka se heikentäisi EU:n yhteistä toimintakykyä taloudessa ja ilmastopolitiikassa."
        ),
        tradeoff_hint="Kansallinen itsemääräämisoikeus vs. syvempi EU-yhteistyö ja ylikansallinen sääntely.",
        rubric_negative_pole="Kannattaa vahvaa ja toimintakykyistä EU:ta, yhteisiä sisämarkkinoita ja ylikansallista päätöksentekoa ilmasto-, talous- ja turvallisuuskysymyksissä.",
        rubric_positive_pole="Haluaa kaventaa EU:n toimivaltaa, korostaa kansallista itsemääräämisoikeutta ja suhtautuu kriittisesti yhteisvelkaan ja EU-sääntelyyn.",
        fallback_followup_1=(
            "Millä konkreettisella politiikka-alueella (esim. metsä- ja ilmastopolitiikka, yhteisvelka, sisämarkkinat, ulkopolitiikka) "
            "EU:lla on nyt liikaa tai liian vähän valtaa?"
        ),
        fallback_followup_2=(
            "Pienenä reunavaltiona Suomi hyötyy vahvasta yhteisestä rintamasta suurvaltoja vastaan, mutta menettää samalla osan kansallisesta liikkumavarasta. "
            "Miten vedät rajan?"
        ),
    ),
]

QUESTIONS_BY_ID: Dict[str, CoreQuestion] = {q.id: q for q in CORE_QUESTIONS_MALLI_A}


def scale_likert_6(answer: Optional[int], polarity: int) -> Optional[float]:
    """Muuntaa 6-portaisen pakotetun vastauksen (1..6) välille [-1.0, +1.0]."""
    if answer is None:
        return None
    try:
        val = int(answer)
    except (TypeError, ValueError):
        return None
    if val < 1 or val > 6:
        return None
    if polarity not in (-1, 1):
        raise ValueError(f"Virheellinen polariteetti: {polarity}")
    return round(polarity * ((val - 3.5) / 2.5), 6)


def compute_numerical_v2(answers: Dict[str, int]) -> Dict[str, float]:
    """Laskee Malli A:n numeeriset akselikoordinaatit (X_num, Y_num) 1–6-vastauksista."""
    x_num_sum, x_w_sum, x_cnt = 0.0, 0.0, 0
    y_num_sum, y_w_sum, y_cnt = 0.0, 0.0, 0

    for q in CORE_QUESTIONS_MALLI_A:
        sc = scale_likert_6(answers.get(q.id), q.polarity)
        if sc is None:
            continue
        if q.axis == "X":
            x_num_sum += sc * q.weight
            x_w_sum += q.weight
            x_cnt += 1
        else:
            y_num_sum += sc * q.weight
            y_w_sum += q.weight
            y_cnt += 1

    x_num = max(-1.0, min(1.0, round(x_num_sum / x_w_sum, 4))) if x_w_sum else 0.0
    y_num = max(-1.0, min(1.0, round(y_num_sum / y_w_sum, 4))) if y_w_sum else 0.0
    return {
        "x_num": x_num,
        "y_num": y_num,
        "x_answered": x_cnt,
        "y_answered": y_cnt,
    }


def export_questions_json(path: Path) -> Path:
    """Tallentaa Malli A:n kysymyspankin JSON-muodossa jatkokäyttöä (esim. Firestore / web) varten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "2.0-malli-a",
        "scale": {"min": 1, "max": 6, "labels": LIKERT_6_LABELS},
        "questions": [asdict(q) for q in CORE_QUESTIONS_MALLI_A],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path

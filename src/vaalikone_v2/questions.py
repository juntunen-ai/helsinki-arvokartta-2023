"""Malli A (20 kysymystä): 20 ortogonaalista trade-off-pääkysymystä (10 Talous X + 10 Arvot Y).

Teemoituksessa on huomioitu mm. vesistönsuojelu, vaelluskalavesistöt, haittaverot ja
saastuttaja maksaa -periaate, valtion monopolit, elinkeinovapaus, maataloustuet,
yksityisyyden suoja ja yksilön itsemääräämisoikeus (inspiroitunut mm. Liberaalipuolueen
puolueohjelman keskeisistä politiikkakysymyksistä, muotoiltuna täysin neutraalisti).

Suunnitteluperiaatteet:
- Pakotettu 6-portainen asteikko (1–6) ilman helppoa keskipistettä:
  s_i = polarity_i * ((answer - 3.5) / 2.5)  ∈ [-1.0, +1.0]
- Täsmälleen 50/50 polariteettitasapaino molemmilla akseleilla (5 × +1, 5 × -1).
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
    # ==================== TALOUSAKSELI (X): 5 × (+1) ja 5 × (-1) ====================
    CoreQuestion(
        id="E1",
        axis="X",
        subdimension="Julkisen talouden sopeutus (menot vs. verot)",
        polarity=+1,
        weight=1.2,
        statement=(
            "Valtiontalouden alijäämä tulee kattaa ensisijaisesti julkisia menoja leikkaamalla veronkorotusten sijaan, "
            "vaikka se heikentäisi osaa julkisista palveluista ja tulonsiirroista."
        ),
        tradeoff_hint="Menoleikkaukset vs. veronkorotukset tai lisävelka.",
        rubric_negative_pole="Puolustaa veronkorotuksia tai julkista rahoitusta palvelutason säilyttämiseksi; torjuu laajat menoleikkaukset.",
        rubric_positive_pole="Priorisoi selkeät menoleikkaukset veronkorotusten ja velkaantumisen sijaan; nimeää konkreettisia säästökohteita.",
        fallback_followup_1=(
            "Mitkä kaksi konkreettista julkisen talouden menoerää tai verolajia muuttaisit ensimmäisenä alijäämän kattamiseksi, "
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
            "vaikka se voisi hidastaa yksityisiä investointeja ja yrittäjyyttä."
        ),
        tradeoff_hint="Tuloerojen kaventaminen ja verotuotot vs. investointien, omistajuuden ja yrittämisen kannustimet.",
        rubric_negative_pole="Kannattaa pääoma- ja suurituloisten verotuksen kiristämistä (esim. osinkoverotus, progressio) hyvinvointivaltion rahoittamiseksi.",
        rubric_positive_pole="Torjuu pääoma- ja tuloverojen kiristämisen tai haluaa keventää ja yksinkertaistaa verotusta investointien ja kasvun vahvistamiseksi.",
        fallback_followup_1=(
            "Mihin konkreettiseen veromuotoon (esim. työn verotus, yhteisövero, osinkoverotus tai sijoitussäästötili) "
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
            "Työttömyysturvaa ja asumistukea tulee porrastaa ja yksinkertaistaa työn vastaanottamisen nopeuttamiseksi, "
            "vaikka se laskisi työttömien toimeentulon tasoa."
        ),
        tradeoff_hint="Työllisyyskannustimet ja tukibyrokratian purku vs. perusturvan taso ja köyhyysriski.",
        rubric_negative_pole="Vastustaa sosiaaliturvan leikkauksia ja korostaa riittävää perusturvaa sekä köyhyyden ehkäisyä ennen kiristyksiä.",
        rubric_positive_pole="Kannattaa tukien porrastusta, vastikkeellisuutta tai yksinkertaista perustilimallia kannustinloukkujen purkamiseksi.",
        fallback_followup_1=(
            "Miten konkreettisesti uudistaisit työttömyys- ja asumistuen yhdistelmää, jotta työn vastaanottaminen olisi aina kannattavaa?"
        ),
        fallback_followup_2=(
            "Tutkimusten mukaan tukien kiristäminen lisää työllisyyttä osalla mutta syventää toimeentulovaikeuksia heikoimmassa asemassa olevilla. "
            "Miten hallitsisit tämän ristiriidan käytännössä?"
        ),
    ),
    CoreQuestion(
        id="E4",
        axis="X",
        subdimension="Julkinen vs. yksityinen sote-tuotanto",
        polarity=-1,
        weight=1.0,
        statement=(
            "Sosiaali-, terveys- ja hoivapalvelut tulee tuottaa ensisijaisesti julkisena omatuotantona, "
            "vaikka yksityiset toimijat ja palvelusetelit voisivat tuottaa osan palveluista kustannustehokkaammin."
        ),
        tradeoff_hint="Julkinen kontrolli ja voittojen rajaaminen vs. kilpailu, valinnanvapaus ja kustannustehokkuus.",
        rubric_negative_pole="Haluaa pitää sote- ja hoivapalvelut vahvasti julkisena omatuotantona ja rajoittaa yksityisten terveysyritysten roolia.",
        rubric_positive_pole="Kannattaa laajaa yksityistä palvelutuotantoa, palveluseteleitä, valinnanvapautta ja kilpailua julkisen rahoituksen puitteissa.",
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
        rubric_positive_pole="Kannattaa laajaa paikallista sopimista, yleissitovuuden purkamista ja työmarkkinoiden vapauttamista.",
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
        subdimension="Valtion omistajuus, monopolit ja teollisuustuet",
        polarity=-1,
        weight=1.0,
        statement=(
            "Valtion tulee säilyttää keskeiset kaupalliset monopolit (kuten Alko ja Veikkaus) sekä omistaa ja tukea strategista teollisuutta julkisin varoin, "
            "vaikka se rajoittaisi kilpailua ja kasvattaisi valtion roolia markkinoilla."
        ),
        tradeoff_hint="Valtion aktiivinen omistaja-, monopoli- ja tukipolitiikka vs. monopolien ja yritystukien purku sekä vapaa kilpailu.",
        rubric_negative_pole="Kannattaa aktiivista valtion omistajuutta, Alkon/Veikkauksen kaltaisten monopolien säilyttämistä ja yritystukia teollisuus- ja ohjaustavoitteisiin.",
        rubric_positive_pole="Vastustaa yritystukia, valtion markkinaomistuksia ja monopoleja; haluaa avata rahapelit lisenssimallille, alkoholin vähittäismyynnin ja raideliikenteen kilpailulle.",
        fallback_followup_1=(
            "Mitkä nykyiset yritystuet, valtion omistusyhtiöt tai monopolit (Alko, Veikkaus, raideliikenne) säilyttäisit ja mistä luopuisit ensimmäisenä?"
        ),
        fallback_followup_2=(
            "Kun kilpailijamaat jakavat miljarditukia teollisuudelleen tai monopolin purku herättää huolta haittojen torjunnasta, "
            "miten punnitset vapaan kilpailun hyödyt ja julkisen ohjauksen tarpeen?"
        ),
    ),
    CoreQuestion(
        id="E7",
        axis="X",
        subdimension="Valtion roolin pienentäminen ja ydintehtävien resurssit",
        polarity=+1,
        weight=1.2,
        statement=(
            "Valtion roolia ja julkisen sektorin tehtäväkenttää tulee pienentää selvästi, jotta rahoitus, työntekijät ja muut resurssit "
            "riittävät valtion ydintehtäviin (kuten turvallisuuteen, oikeusvaltioon ja perusopetukseen), "
            "vaikka monista nykyisistä julkisista tuista ja lisäpalveluista jouduttaisiin luopumaan."
        ),
        tradeoff_hint="Kapea, resursseiltaan vahva ydintehtävävaltio vs. laaja hyvinvointivaltio ja julkisen sektorin kattava tehtäväkenttä.",
        rubric_negative_pole="Puolustaa laajaa hyvinvointivaltiota ja julkisen sektorin kattavaa palveluroolia; ratkaisee rahoitus- ja työvoimahaasteet mieluummin veropohjaa vahvistamalla tai tuottavuudella kuin tehtäviä karsimalla.",
        rubric_positive_pole="Kannattaa valtion roolin ja julkisen sektorin koon selkeää pienentämistä, jotta verorahat, työntekijät ja muut resurssit riittävät valtion ydintehtäviin.",
        fallback_followup_1=(
            "Mitkä tehtävät kuuluvat mielestäsi ehdottomasti valtion ydintehtäviin, ja mistä nykyisistä julkisista tehtävistä, virastoista tai tuista "
            "siirtäisit rahoitusta ja työvoimaa niihin (tai miten muuten turvaisit resurssit)?"
        ),
        fallback_followup_2=(
            "Jos työikäisen väestön supistuessa julkiselle sektorille ei riitä sekä työntekijöitä että verorahoja kaikkien nykyisten tehtävien hoitamiseen, "
            "kumpi joustaa mielestäsi ensin: valtion tehtävien määrä vai palveluiden laatu ja veroaste?"
        ),
    ),
    CoreQuestion(
        id="E8",
        axis="X",
        subdimension="Maataloustuet ja ruoantuotannon markkinaehtoisuus",
        polarity=-1,
        weight=0.9,
        statement=(
            "Maatalouden laajat julkiset tuet tulee säilyttää kotimaisen ruoantuotannon ja maaseudun elinvoiman turvaamiseksi, "
            "vaikka ne vääristäisivät markkinoita ja rasittaisivat julkista taloutta."
        ),
        tradeoff_hint="Huoltovarmuus ja kotimainen maatalous vs. tukien karsiminen ja markkinaehtoinen ruoantuotanto.",
        rubric_negative_pole="Puolustaa nykyisiä tai laajempia maatalous- ja aluetukia kotimaisen tuotannon ja maaseudun turvaamiseksi.",
        rubric_positive_pole="Haluaa karsia markkinoita vääristäviä maataloustukia sekä Suomessa että EU:ssa ja siirtyä markkinaehtoiseen tuotantoon.",
        fallback_followup_1=(
            "Miten erottaisit välttämättömän huoltovarmuuden ylläpidon ja markkinoita vääristävän tuotantotuen käytännössä?"
        ),
        fallback_followup_2=(
            "Jos tukien leikkaaminen vähentäisi kotimaisten tilojen määrää mutta vapauttaisi satoja miljoonia veronkevennyksiin tai ympäristötoimiin, "
            "missä menee hyväksyttävä raja?"
        ),
    ),
    CoreQuestion(
        id="E9",
        axis="X",
        subdimension="Elinkeinovapaus, luvanvaraisuudet ja kaavoitus",
        polarity=+1,
        weight=1.0,
        statement=(
            "Elinkeinotoiminnan luvanvaraisuuksia ja rakentamisen sääntelyä tulee purkaa merkittävästi kilpailun ja tarjonnan lisäämiseksi, "
            "vaikka viranomaisten ennakkovalvonta kevenisi."
        ),
        tradeoff_hint="Kevyempi sääntely, nopea kaavoitus ja yrittäjyys vs. tiukka viranomaisvalvonta ja ennakkosääntely.",
        rubric_negative_pole="Pitää vahvaa ennakkosääntelyä, lupajärjestelmiä ja tiukkaa julkista kaavoituskontrollia välttämättömänä.",
        rubric_positive_pole="Kannattaa normien ja luvanvaraisuuksien purkamista, joustavampaa kaavoitusta ja jälkivalvontaan siirtymistä.",
        fallback_followup_1=(
            "Nimeä yksi tai kaksi konkreettista lupaa, normia tai kaavoitusmääräystä, jota keventäisit tai puolustaisit erityisesti."
        ),
        fallback_followup_2=(
            "Kevyempi ennakkovalvonta voi lisätä väärinkäytösten riskiä osalla toimijoista, kun taas raskas lupabyrokratia estää uusia yrittäjiä. "
            "Miten rakentaisit toimivan valvonnan?"
        ),
    ),
    CoreQuestion(
        id="E10",
        axis="X",
        subdimension="Korkeakoulutuksen rahoitus ja lukukausimaksut",
        polarity=-1,
        weight=0.9,
        statement=(
            "Korkeakoulutuksen tulee pysyä täysin verorahoitteisena ja maksuttomana ilman lukukausimaksuja, "
            "vaikka koulutuksen rahoituspohja jäisi riippuvaiseksi valtion budjetista."
        ),
        tradeoff_hint="Täysi maksuttomuus ja verorahoitus vs. yksityinen rahoitus, lukukausimaksut ja tuloperusteiset lainat.",
        rubric_negative_pole="Puolustaa täysin maksutonta, verovaroin rahoitettua korkeakoulutusta ja torjuu lukukausimaksut.",
        rubric_positive_pole="Suhtautuu avoimesti lukukausimaksuihin, tuloperusteisiin opintolainoihin tai yksityiseen koulutusrahoitukseen laadun vahvistamiseksi.",
        fallback_followup_1=(
            "Miten turvaisit suomalaisten yliopistojen ja tutkimuksen kansainvälisen kilpailukyvyn seuraavan 10 vuoden aikana?"
        ),
        fallback_followup_2=(
            "Miten arvioit tasapainoa koulutuksen yhdenvertaisen saavutettavuuden ja sen välillä, että korkeakoulutetut hyötyvät tutkinnostaan taloudellisesti?"
        ),
    ),
    # ==================== ARVOAKSELI (Y / GAL-TAN): 5 × (-1) ja 5 × (+1) ====================
    CoreQuestion(
        id="V1",
        axis="Y",
        subdimension="Ilmastopolitiikka, päästöhinnoittelu ja energia",
        polarity=-1,
        weight=1.2,
        statement=(
            "Suomen tulee kiristää päästöhinnoittelua ja luopua polttoturpeen sekä muiden ympäristöhaitallisten energiamuotojen verotuista, "
            "vaikka se nostaisi energian ja liikkumisen kustannuksia lyhyellä aikavälillä."
        ),
        tradeoff_hint="Kunnianhimoinen päästöhinnoittelu ja puhtaan energian ohjaus vs. autoilun ja energian hinta.",
        rubric_negative_pole="Kannattaa päästökaupan laajentamista, haittaveroja ja fossiilisten/turpeen tukien purkua ilmastotavoitteiden saavuttamiseksi.",
        rubric_positive_pole="Priorisoi polttoaineiden ja energian alhaista hintaa sekä kotimaisen turpeen/autoilun asemaa ilmastokiristysten sijaan.",
        fallback_followup_1=(
            "Mitkä päästökaupan ulkopuoliset alat (esim. liikenne, maankäyttö, lämmitys) ottaisit ensimmäisenä päästöhinnoittelun piiriin tai jättäisit sen ulkopuolelle?"
        ),
        fallback_followup_2=(
            "Jos päästöjen hinnoittelu nostaa liikkumisen kustannuksia erityisesti harvaan asutuilla alueilla, kompensoisitko sitä muuta verotusta keventämällä vai lieventämällä ilmastotoimia?"
        ),
    ),
    CoreQuestion(
        id="V2",
        axis="Y",
        subdimension="Vesistönsuojelu ja ulkoishaittojen korvausvastuu",
        polarity=-1,
        weight=1.2,
        statement=(
            "Vesilainsäädäntöä tulee kiristää niin, että vesistöjen kuormittajille (kuten maatalous, kaivokset ja teollisuus) "
            "asetetaan täysi taloudellinen korvaus- ja haittaverovastuu ulkoishaitoista, vaikka se nostaisi tuotantokustannuksia."
        ),
        tradeoff_hint="Vesistöjen ja Itämeren ekologinen tila (saastuttaja maksaa) vs. maatalouden, kaivosten ja teollisuuden kustannukset.",
        rubric_negative_pole="Kannattaa tiukkaa vesilainsäädäntöä, saastuttaja maksaa -periaatetta, ravinnevalumien vähentämistä ja todellista vahingonkorvausvastuuta vesistöhaitoista.",
        rubric_positive_pole="Priorisoi kaivos-, metsä- ja maatalouselinkeinojen toimintaedellytyksiä ja suhtautuu varauksellisesti uusiin vesistömaksuihin tai tiukempiin päästörajoihin.",
        fallback_followup_1=(
            "Millä konkreettisilla keinoilla (esim. ravinnevalumien haittavero, kaivosten täysi vakuus- ja korvausvastuu, suojavyöhykkeet) "
            "parantaisit sisävesien ja Itämeren tilaa?"
        ),
        fallback_followup_2=(
            "Jos vesistökuormituksen tiukka hinnoittelu heikentäisi osan maatiloista tai kaivoshankkeista kannattavuutta, "
            "missä määrin elinkeinon tulisi sopeutua vesistöjen kantokykyyn?"
        ),
    ),
    CoreQuestion(
        id="V3",
        axis="Y",
        subdimension="Vaelluskalavesistöt ja jokiluonnon ennallistaminen",
        polarity=-1,
        weight=1.0,
        statement=(
            "Vaelluskalavesistöissä sijaitsevat vesivoimalaitokset tulee velvoittaa turvaamaan kalojen luontainen elinkierto "
            "ja jokiluonnon ennallistaminen, vaikka se vähentäisi säätövoiman tuotantoa ja nostaisi energiayhtiöiden kustannuksia."
        ),
        tradeoff_hint="Vaelluskalojen ja jokiekosysteemien elpyminen vs. vesivoiman säätökapasiteetti ja voimaloiden omistajien kustannukset.",
        rubric_negative_pole="Kannattaa voimalaitosten velvoittamista luontaisen vaelluskierron turvaamiseen, kalateiden ja patojen purun kokonaisvaltaista edistämistä jokiluonnon puolesta.",
        rubric_positive_pole="Priorisoi vesivoiman sähköntuotantoa ja säätövoimaa sekä nykyisiä lupaehtoja jokien ennallistamisvelvoitteiden sijaan.",
        fallback_followup_1=(
            "Pitäisikö vanhojen vesivoimaloiden lupaehtoja päivittää lailla luonnonkierron turvaamiseksi, ja kenen kuuluisi maksaa ohitusuomat tai pienten patojen purku?"
        ),
        fallback_followup_2=(
            "Kun tuulivoiman kasvu lisää säätövoiman tarvetta sähköverkossa, miten sovittaisit yhteen huoltovarmuuden ja uhanalaisten vaelluskalakantojen elvyttämisen?"
        ),
    ),
    CoreQuestion(
        id="V4",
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
            "Mitä konkreettisia muutoksia tekisit rikoslakiin, poliisin toimintaan tai koulujen arkeen kantasi mukaisesti?"
        ),
        fallback_followup_2=(
            "Tutkimusten mukaan rangaistusten koventaminen vähentää uusintarikollisuutta rajallisesti verrattuna varhaiseen puuttumiseen, "
            "mutta uhrien oikeustaju vaatii selkeitä seurauksia. Miten punnitset näitä keskenään?"
        ),
    ),
    CoreQuestion(
        id="V5",
        axis="Y",
        subdimension="Yksilönvapaus, päihdepolitiikka ja itsemääräämisoikeus",
        polarity=-1,
        weight=1.1,
        statement=(
            "Aikuisten elämäntapoja rajoittavaa holhousta (kuten tiukkaa päihdepolitiikkaa) tulee purkaa tutkitun tiedon pohjalta "
            "ja vahvistaa yksilön itsemääräämisoikeutta (ml. vähemmistöjen oikeudet ja eutanasia), vaikka se herättäisi vastustusta perinteisissä yhteisöissä."
        ),
        tradeoff_hint="Yksilön itsemääräämisoikeus ja arvoliberalismi vs. perinteiset normit ja rajoittava sääntely.",
        rubric_negative_pole="Puolustaa vahvasti yksilön itsemääräämisoikeutta, eutanasiaa, vähemmistöoikeuksia sekä tutkittuun tietoon ja haittojen vähentämiseen perustuvaa päihdepolitiikkaa.",
        rubric_positive_pole="Kannattaa perinteisiä moraali- ja yhteisönormeja sekä tiukkaa päihdepolitiikkaa; suhtautuu varauksellisesti arvoliberaaleihin lakiuudistuksiin.",
        fallback_followup_1=(
            "Missä yksittäisessä kysymyksessä (esim. kannabiksen sääntely, käyttöhuoneet, eutanasia, sukupuolen itsemääräämisoikeus) "
            "näkisit suurimman muutostarpeen tai rajan?"
        ),
        fallback_followup_2=(
            "Missä kohdassa yksilön itsemääräämisoikeuden tulee mielestäsi väistyä muiden ihmisten suojelemisen, kansanterveyden tai yhteisön arvojen tieltä?"
        ),
    ),
    CoreQuestion(
        id="V6",
        axis="Y",
        subdimension="Humanitaarinen maahanmuutto ja kansalaisuusehdot",
        polarity=+1,
        weight=1.2,
        statement=(
            "Suomen tulee rajoittaa humanitaarista maahanmuuttoa ja kiristää oleskelulupa- sekä kansalaisuusehtoja merkittävästi, "
            "vaikka se heikentäisi Suomen kansainvälistä mainetta ihmisoikeuskysymyksissä."
        ),
        tradeoff_hint="Tiukka rajapolitiikka ja lähialueapu vs. humanitaarinen vastaanotto ja ihmisoikeuslinja.",
        rubric_negative_pole="Puolustaa humanitaarista maahanmuuttoa, pakolaiskiintiöitä ja oikeusvaltiollisia kansainvälisiä ihmisoikeussopimuksia.",
        rubric_positive_pole="Haluaa leikata kiintiöpakolaisia ja humanitaarista maahanmuuttoa, painottaa lähialueapua ja kiristää kansalaisuusehtoja selvästi.",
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
        id="V7",
        axis="Y",
        subdimension="Työperäinen maahanmuutto ja avoimuus",
        polarity=-1,
        weight=1.0,
        statement=(
            "Työperäisen maahanmuuton esteet ja tarveharkinta tulee poistaa sekä kielivaatimuksista joustaa osaajapulan ratkaisemiseksi, "
            "vaikka työelämä ja arkikieli muuttuisivat englanninkielisemmiksi."
        ),
        tradeoff_hint="Avoin työvoiman liikkuvuus ja kansainvälisyys vs. kansalliskielten asema ja työmarkkinoiden suojelu.",
        rubric_negative_pole="Kannattaa vapaata työperäistä maahanmuuttoa, saatavuusharkinnan poistoa ja joustavia kielivaatimuksia itsensä elättäville maahanmuuttajille.",
        rubric_positive_pole="Suhtautuu varauksellisesti työperäisen maahanmuuton laajentamiseen ja pitää tiukasti kiinni saatavuusharkinnasta sekä suomen/ruotsin kielen vaatimuksista.",
        fallback_followup_1=(
            "Millä aloilla (esim. sote, teknologia, palvelut) kielivaatimuksista voisi mielestäsi joustaa ja missä kotimaisten kielten osaamisen on oltava ehdotonta?"
        ),
        fallback_followup_2=(
            "Miten estäisit sen, että joustavammat työluvat ja kielivaatimukset johtavat työehtojen polkemiseen tai kotimaisten kielten aseman heikkenemiseen?"
        ),
    ),
    CoreQuestion(
        id="V8",
        axis="Y",
        subdimension="Kansallinen suvereniteetti vs. EU-integraatio",
        polarity=+1,
        weight=0.9,
        statement=(
            "Päätösvaltaa tulee palauttaa EU:lta takaisin kansallisvaltioille, "
            "vaikka se heikentäisi EU:n yhteistä toimintakykyä sisämarkkinoilla, kauppapolitiikassa ja ilmastotoimissa."
        ),
        tradeoff_hint="Kansallinen itsemääräämisoikeus vs. syvempi EU-yhteistyö ja yhteiset sisämarkkinat.",
        rubric_negative_pole="Kannattaa vahvaa ja toimintakykyistä EU:ta, vapaita sisämarkkinoita ja ylikansallista päätöksentekoa ilmasto-, kauppa- ja turvallisuuskysymyksissä.",
        rubric_positive_pole="Haluaa kaventaa EU:n toimivaltaa, korostaa kansallista itsemääräämisoikeutta ja suhtautuu kriittisesti EU-sääntelyyn ja yhteisvastuuseen.",
        fallback_followup_1=(
            "Millä konkreettisella politiikka-alueella (esim. sisämarkkinat, metsä- ja ilmastopolitiikka, yhteisvelka, ulkopolitiikka) "
            "EU:lla on nyt liikaa tai liian vähän valtaa?"
        ),
        fallback_followup_2=(
            "Pienenä reunavaltiona Suomi hyötyy vahvasta yhteisestä rintamasta suurvaltoja vastaan, mutta menettää samalla osan kansallisesta liikkumavarasta. "
            "Miten vedät rajan?"
        ),
    ),
    CoreQuestion(
        id="V9",
        axis="Y",
        subdimension="Viranomaisten valvontavaltuudet vs. yksityisyyden suoja",
        polarity=+1,
        weight=1.0,
        statement=(
            "Poliisin ja viranomaisten digitaalisia tiedonhankinta- ja valvontavaltuuksia tulee laajentaa rikollisuuden torjumiseksi, "
            "vaikka se kaventaisi kansalaisten yksityisyyden suojaa."
        ),
        tradeoff_hint="Sisäinen turvallisuus ja viranomaisten toimivaltuudet vs. yksityisyyden suoja ja kansalaisvapaudet.",
        rubric_negative_pole="Puolustaa tiukasti yksityisyyden suojaa, viestintäsalaisuutta ja oikeusvaltiollisia rajoja viranomaisten valvonnalle.",
        rubric_positive_pole="Kannattaa poliisin ja tiedustelun laajempia valvonta-, rekisteri- ja tiedonhankintavaltuuksia turvallisuuden vahvistamiseksi.",
        fallback_followup_1=(
            "Missä menee ehdoton raja sille, millaisia tietoja viranomainen saa kerätä tai yhdistellä ilman konkreettista rikosepäilyä?"
        ),
        fallback_followup_2=(
            "Jos laajemmat digitaaliset valtuudet auttaisivat estämään vakavaa järjestäytynyttä rikollisuutta mutta heikentäisivät yleistä viestintäsalaisuutta, "
            "kumpi periaate voittaa?"
        ),
    ),
    CoreQuestion(
        id="V10",
        axis="Y",
        subdimension="Luonnonvarojen hyödyntäminen vs. luonnon monimuotoisuus",
        polarity=+1,
        weight=1.0,
        statement=(
            "Metsien, kaivannaisvarojen ja maankäytön taloudellinen hyödyntäminen tulee asettaa etusijalle, "
            "vaikka se hidastaisi uhanalaisten elinympäristöjen ennallistamista ja luonnon monimuotoisuuden elpymistä."
        ),
        tradeoff_hint="Luonnonvarojen talouskäyttö vs. luonnon monimuotoisuus, vapaaehtoinen ennallistaminen ja suojelu.",
        rubric_negative_pole="Priorisoi luonnon monimuotoisuuden, uhanalaisten lajien suojelun ja elinympäristöjen ennallistamisen (esim. luonnonarvomarkkinat ja suojelualueet).",
        rubric_positive_pole="Priorisoi metsätalouden, kaivostoiminnan ja maankäytön vapaan hyödyntämisen uusien suojelu- ja ennallistamisvelvoitteiden edelle.",
        fallback_followup_1=(
            "Miten yhdistäisit maanomistajien omaisuudensuojan ja uhanalaisten elinympäristöjen suojelun (esim. luonnonarvomarkkinat, vapaaehtoiset korvaukset tai lainsäädäntö)?"
        ),
        fallback_followup_2=(
            "Jos vapaaehtoiset keinot eivät riitä pysäyttämään luontokatoa sovitussa aikataulussa, olisitko valmis sitoviin rajoituksiin vai joustaisitko suojelutavoitteesta?"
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
    """Tallentaa Malli A:n 20 kysymyksen pankin JSON-muodossa jatkokäyttöä (esim. Firestore / web) varten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "2.0-malli-a-20q-hybrid",
        "followup_policy": {
            "followup_1": "standardized_identical_for_all",
            "followup_2": "adaptive_llm_based_on_answers",
        },
        "scale": {"min": 1, "max": 6, "labels": LIKERT_6_LABELS},
        "questions": [asdict(q) for q in CORE_QUESTIONS_MALLI_A],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path

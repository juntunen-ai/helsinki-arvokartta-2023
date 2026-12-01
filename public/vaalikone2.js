/**
 * Liberaali vaalikone (Malli A) – Web-moduuli Firebase Hostingiin, Firebase AI Logiciin & Cloud Firestoreen.
 *
 * Hybridimalli (20 pääkysymystä × 2 jatkokysymystä):
 * - Jatkokysymys 1 (vakioitu): täsmälleen sama kaikille vastaajille (vertailukelpoisuus & tasapuolisuus).
 * - Jatkokysymys 2 (adaptiivinen): live-Gemini-kielimalli (Firebase AI Logic) räätälöi neutraalin
 *   jatkokysymyksen vastaajan 1–6-valinnan, perustelun ja 1. jatkovastauksen pohjalta (automaattinen
 *   varamoottori jos yhteys tai kiintiö katkeaa).
 * - Sokea rubriikkipisteytys: Firebase AI Logic (Gemini) arvioi vastaukset ilman nimeä tai puoluetta
 *   ja sijoittaa tuloksen Helsingin 2023 nelikentälle epävarmuussäteen ja lähimpien ehdokkaiden kanssa.
 * - Nimetön Firestore-tallennus (`anonymous_submissions`): tallentaa vastaukset ja pisteet täysin
 *   nimettömänä tilastollista analyysia varten (tiukka write-once-sääntö, ei PII-kenttiä).
 */

const FIREBASE_SDK_VERSION = "13.4.0";

const FIREBASE_WEB_CONFIG = {
  projectId: "helsinki-arvokartta-2023",
  appId: "1:640443091094:web:6e7ec2defe1f71a67c1ab7",
  storageBucket: "helsinki-arvokartta-2023.firebasestorage.app",
  apiKey: "AIzaSyCErPyeYHZ7Z5kzmzdaEFzyywTXFqwDRBc",
  authDomain: "helsinki-arvokartta-2023.firebaseapp.com",
  messagingSenderId: "640443091094",
};

// Aseta Firebase Console > App Check > reCAPTCHA Enterprise site key tähän kun App Check otetaan käyttöön.
const FIREBASE_APP_CHECK_RECAPTCHA_SITE_KEY = "";

// Firebase AI Logic -tuetut mallit (Gemini Developer API, ei vaadi laskutusta)
const AI_LOGIC_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"];

const VALID_QUESTION_IDS = new Set([
  "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10",
  "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
]);

let firebaseServicesPromise = null;

async function getFirebaseServices() {
  if (!firebaseServicesPromise) {
    firebaseServicesPromise = (async () => {
      const base = `https://www.gstatic.com/firebasejs/${FIREBASE_SDK_VERSION}`;
      const [appMod, fsMod, aiMod] = await Promise.all([
        import(`${base}/firebase-app.js`),
        import(`${base}/firebase-firestore.js`),
        import(`${base}/firebase-ai.js`),
      ]);
      const app = appMod.getApps().length > 0
        ? appMod.getApps()[0]
        : appMod.initializeApp(FIREBASE_WEB_CONFIG);

      if (FIREBASE_APP_CHECK_RECAPTCHA_SITE_KEY) {
        const appCheckMod = await import(`${base}/firebase-app-check.js`);
        appCheckMod.initializeAppCheck(app, {
          provider: new appCheckMod.ReCaptchaEnterpriseProvider(FIREBASE_APP_CHECK_RECAPTCHA_SITE_KEY),
          isTokenAutoRefreshEnabled: true,
        });
      }

      const db = fsMod.getFirestore(app);
      const ai = aiMod.getAI(app, { backend: new aiMod.GoogleAIBackend() });

      return {
        app,
        db,
        ai,
        collection: fsMod.collection,
        addDoc: fsMod.addDoc,
        serverTimestamp: fsMod.serverTimestamp,
        getGenerativeModel: aiMod.getGenerativeModel,
        Schema: aiMod.Schema,
      };
    })();
  }
  return firebaseServicesPromise;
}

const STORAGE_KEY = "vaalikone_v2_records_v1";

const LIKERT_6_LABELS = {
  1: "1 – Täysin eri mieltä",
  2: "2 – Melko eri mieltä",
  3: "3 – Hieman eri mieltä",
  4: "4 – Hieman samaa mieltä",
  5: "5 – Melko samaa mieltä",
  6: "6 – Täysin samaa mieltä",
};

const NEUTRAL_INTERVIEWER_SYSTEM_PROMPT = `Olet puolueeton, asiallinen suomalainen vaalikonehaastattelija.
Tehtäväsi on esittää vastaajalle (ehdokkaalle tai äänestäjälle) täsmälleen YKSI lyhyt, neutraali jatkokysymys.
EHDOTTOMAT SÄÄNNÖT:
1. Älä koskaan moralisoi, kehu, väittele vastaan tai paljasta omaa poliittista kantaasi.
2. Käytä täsmälleen samaa arvostavaa ja neutraalia sävyä riippumatta siitä, onko vastaaja oikealla, vasemmalla, liberaali tai konservatiivi.
3. Enintään 2 lausetta (max ~35 sanaa). Ei ladattuja tai johdattelevia adjektiiveja.
4. Viittaa luontevasti vastaajan äskeiseen vastaukseen ja kysy kipurajaa tai vastanäkökulman puntarointia.
5. Älä koskaan mainitse tai arvaile vastaajan puoluetta tai nimeä.`;

const BLIND_SCORER_SYSTEM_PROMPT = `Olet tiukan tieteellinen, täysin poliittisesti sitoutumaton politiikan tutkija.
Sinulle annetaan nimettömän ja puolueettoman vastaajan haastattelutranskripti (sokea arviointi).
ET TIEDÄ vastaajan nimeä etkä puoluetta – älä koskaan arvaile tai mainitse niitä.
Arvioi jokainen vastattu kysymys rubriikin mukaan välillä [-1.0, +1.0]:
- X (Talous): -1.0 = vahva vasemmisto/julkinen ohjaus, +1.0 = vahva oikeisto/markkinavapaus.
- Y (Arvot / GAL-TAN): -1.0 = vahva liberaali/vihreä/yksilönvapaus, +1.0 = vahva konservatiivi/perinteet/kansallinen.
Palauta aina validi JSON-objekti pyydetyn skeeman mukaisesti suomeksi.`;

// Sokean rubriikkiarvioijan deterministinen vihjesanasto (vastaa src/vaalikone_v2/scorer.py -mallia)
const LEFT_CUES = [
  "veronkorotus", "pääomatulovero", "progressi", "julkinen omatuotanto", "hyvinvointivaltio",
  "yleissitov", "ammattiliit", "perusturva", "köyhyy", "tuloero", "julkisin varoin",
  "valtion omist", "omistajaohjaus", "maksuton korkeakoulu", "maataloustuki", "monopolin säilytt",
];
const RIGHT_CUES = [
  "menoleikkau", "leikata", "karsia", "veronkevenn", "paikallinen sopiminen", "paikallista sopimista",
  "kilpailukyky", "yksityinen", "palveluseteli", "yritystukien purk", "markkinavapaus",
  "porrast", "kannustin", "omistajuus", "yksityist", "monopolien purk", "lisenssimalli",
  "elinkeinovapau", "luvanvaraisu", "normien purk", "ydintehtäv", "markkinaehtoi", "lukukausimaksu",
];
const LIB_CUES = [
  "hiilinielu", "ilmastotoim", "päästö", "luonnonsuojel", "yksilönvapau", "vähemmistö",
  "ihmisoikeu", "monimuotoisu", "työperäinen", "käyttöhuone", "eu-yhteistyö", "kansainväl",
  "itsemääräämisoikeu", "ennallist", "suojelu", "vesistö", "vaelluskala", "kalatie", "ohitusuoma",
  "saastuttaja maksaa", "ulkoishaitt", "haittavero", "yksityisyyden suoja", "viestintäsalaisu",
  "eutanasia", "tarveharkinnan poist", "luonnonarvomarkkin",
];
const CONS_CUES = [
  "perinteis", "kovemmat rangaistuk", "kuri", "järjestys", "kansallinen", "suvereniteet",
  "rajoittaa maahanmuutto", "kiintiöpakolais", "autoil", "metsätalou", "hakkuu", "lähialueapu",
  "kansalaisuusehdo", "rajaturvallisu", "eu-sääntely", "säätövoima", "valvontavaltuu", "tiedustelu",
];
const HEDGE_CUES = [
  "toisaalta", "riippuu tilanteesta", "tapauskohtaisesti", "ei yksiselitteis", "vaikea sanoa",
  "molemmissa on puolensa", "tasapaino on tärkeä",
];
const CONCRETE_CUES = [
  "miljoona", "miljardi", "prosentt", "%", "€", "euroa", "laki", "veropohja", "kiintiö",
  "ensimmäisenä", "kipuraja", "konkreettisesti", "suojellaan", "poistaisin", "sallisin",
  "kiristäisin", "leikkaisin", "lisenssi", "haittavero", "korvausvastuu", "kalatie",
];

const v2State = {
  loaded: false,
  questions: [],
  questionsById: {},
  refCandidates: [],
  currentIndex: 0,
  role: "Ehdokas",
  alpha: 0.5,
  records: {}, // { [qId]: { question_id, likert_answer, initial_explanation, followup_1_question, followup_1_answer, followup_2_question, followup_2_answer, followup_2_source } }
  assessment: null,
  activeSubtab: "interview",
  isGeneratingF2: false,
  isScoring: false,
  lastSavedFingerprint: "",
};

function clamp(val, min = -1, max = 1) {
  return Math.max(min, Math.min(max, val));
}

function fmtSigned(val) {
  const n = Number(val);
  const absFixed = Math.abs(n).toFixed(2);
  if (absFixed === "0.00") return "+0.00";
  return (n >= 0 ? "+" : "-") + absFixed;
}

function scaleLikert6(answer, polarity) {
  const val = Number(answer);
  if (!Number.isInteger(val) || val < 1 || val > 6) return null;
  return Number((polarity * ((val - 3.5) / 2.5)).toFixed(6));
}

function loadSavedRecords() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function persistRecords() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(v2State.records));
  } catch {
    // ignore quota errors
  }
}

/**
 * Luo neutraalin, vastaukseen reagoivan 2. jatkokysymyksen paikallisesti varamoottorina,
 * jos Firebase AI Logic (Gemini) ei ole tilapäisesti tavoitettavissa.
 */
function generateLocalAdaptiveFollowup2(q, likertAnswer, initialExplanation, followup1Answer) {
  const agrees = Number(likertAnswer) >= 4;
  const combined = `${initialExplanation || ""} ${followup1Answer || ""}`.trim();
  const stancePhrase = agrees
    ? `Valitsit kannan "${LIKERT_6_LABELS[likertAnswer]}" (väitteen puolesta)`
    : `Valitsit kannan "${LIKERT_6_LABELS[likertAnswer]}" (väitettä vastaan)`;

  let refSnippet = "";
  if (combined.length >= 16) {
    const firstSentence = combined.split(/[.!?\n]/)[0].trim();
    if (firstSentence.length >= 12) {
      const clipped = firstSentence.length > 90 ? `${firstSentence.slice(0, 87).trim()}…` : firstSentence;
      refSnippet = ` ja perustelit asiaa näin: "${clipped}"`;
    }
  }

  return `${stancePhrase}${refSnippet}. ${q.fallback_followup_2}`;
}

async function generateAdaptiveFollowup2(q, likertAnswer, initialExplanation, followup1Question, followup1Answer) {
  const prompt = `PÄÄVÄITE (${q.id}, ${q.subdimension}):
"${q.statement}"
Keskeinen jännite: ${q.tradeoff_hint}

VASTAAJAN NUMEERINEN VALINTA (1–6): ${LIKERT_6_LABELS[likertAnswer]}
VASTAAJAN PERUSTELU: "${initialExplanation || "(ei vapaata perustelua)"}"

VAKIOITU JATKOKYSYMYS 1: "${followup1Question}"
VASTAAJAN VASTAUS 1: "${followup1Answer || "(ei vastausta)"}"

TEHTÄVÄ:
Esitä JATKOKYSYMYS 2 (steelman_stress_test): Esitä neutraalisti ja rakentavasti vahvin asiallinen vastanäkökulma tai reunaehto vastaajan kannalle, viittaa lyhyesti hänen äskeisiin vastauksiinsa, ja kysy missä hänen kipurajansa menee.`;

  try {
    const { ai, getGenerativeModel, Schema } = await getFirebaseServices();
    const responseSchema = Schema.object({
      properties: {
        question_text: Schema.string({
          description: "Ytimekäs, täysin neutraali suomenkielinen jatkokysymys (1–2 lausetta, ei moralisointia).",
        }),
        internal_probe_goal: Schema.string({
          description: "Lyhyt sisäinen kuvaus kipurajasta tai nyanssista.",
        }),
      },
    });

    for (const modelName of AI_LOGIC_MODELS) {
      try {
        const model = getGenerativeModel(ai, {
          model: modelName,
          systemInstruction: NEUTRAL_INTERVIEWER_SYSTEM_PROMPT,
          generationConfig: {
            temperature: 0.0,
            maxOutputTokens: 320,
            responseMimeType: "application/json",
            responseSchema,
          },
        });
        const result = await model.generateContent(prompt);
        const parsed = JSON.parse(result.response.text());
        if (parsed?.question_text && parsed.question_text.trim().length >= 15) {
          return { question_text: parsed.question_text.trim(), source: "gemini" };
        }
      } catch (modelErr) {
        console.warn(`Firebase AI Logic (${modelName}) jatkokysymys epäonnistui:`, modelErr);
      }
    }
  } catch (err) {
    console.warn("Firebase AI Logic -alustus epäonnistui, käytetään paikallista varamoottoria:", err);
  }

  return {
    question_text: generateLocalAdaptiveFollowup2(q, likertAnswer, initialExplanation, followup1Answer),
    source: "adaptive_local",
  };
}

function countCues(textLower, cues) {
  let count = 0;
  for (const cue of cues) {
    if (textLower.includes(cue)) count += 1;
  }
  return count;
}

function scoreLocalBlind(records, alpha) {
  const qScores = [];
  let xNumSum = 0, xNumW = 0, yNumSum = 0, yNumW = 0;
  let xQualSum = 0, xQualW = 0, yQualSum = 0, yQualW = 0;

  for (const rec of records) {
    const q = v2State.questionsById[rec.question_id];
    if (!q) continue;
    const numScore = scaleLikert6(rec.likert_answer, q.polarity) ?? 0.0;
    const texts = [rec.initial_explanation, rec.followup_1_answer, rec.followup_2_answer]
      .map((s) => (s || "").trim())
      .filter(Boolean);
    const fullText = texts.join(" ");
    const low = fullText.toLowerCase();

    let qualScore = numScore;
    if (fullText.length > 0) {
      if (q.axis === "X") {
        const lHits = countCues(low, LEFT_CUES);
        const rHits = countCues(low, RIGHT_CUES);
        if (lHits + rHits > 0) {
          const lex = (rHits - lHits) / (rHits + lHits);
          qualScore = 0.55 * numScore + 0.45 * lex;
        }
      } else {
        const libHits = countCues(low, LIB_CUES);
        const consHits = countCues(low, CONS_CUES);
        if (libHits + consHits > 0) {
          const lex = (consHits - libHits) / (consHits + libHits);
          qualScore = 0.55 * numScore + 0.45 * lex;
        }
      }
    }
    qualScore = clamp(Number(qualScore.toFixed(3)), -1, 1);

    const concreteHits = countCues(low, CONCRETE_CUES);
    const hedgeHits = countCues(low, HEDGE_CUES);
    const lengthBonus = Math.min(35, fullText.length / 8.0);
    const concreteness = clamp(Math.round(25 + lengthBonus + concreteHits * 11 - hedgeHits * 14), 5, 100);
    const diff = Math.abs(qualScore - numScore);
    const consistency = clamp(Math.round(100 - diff * 55 - hedgeHits * 8), 15, 100);
    const uncertainty = clamp(Number((0.36 - (concreteness / 100) * 0.24 + hedgeHits * 0.04).toFixed(3)), 0.06, 0.48);

    const quote = texts.length > 0
      ? (texts[texts.length - 1].length > 140 ? `${texts[texts.length - 1].slice(0, 137)}…` : texts[texts.length - 1])
      : "(ei sanallista perustelua)";

    const rationale = fullText.length > 0
      ? `Sokea rubriikkiarvio: numerokanta ${fmtSigned(numScore)}, tekstiperustelun suunta ${fmtSigned(qualScore)}, konkretiataso ${concreteness}/100.`
      : `Vain numeerinen vastaus (${LIKERT_6_LABELS[rec.likert_answer]}), ei avoimia perusteluita.`;

    qScores.push({
      question_id: q.id,
      axis: q.axis,
      subdimension: q.subdimension,
      qualitative_score: qualScore,
      concreteness,
      consistency_with_number: consistency,
      uncertainty,
      supporting_quote: quote,
      rationale,
    });

    if (q.axis === "X") {
      xNumSum += numScore * q.weight;
      xNumW += q.weight;
      xQualSum += qualScore * q.weight;
      xQualW += q.weight;
    } else {
      yNumSum += numScore * q.weight;
      yNumW += q.weight;
      yQualSum += qualScore * q.weight;
      yQualW += q.weight;
    }
  }

  const xNum = xNumW > 0 ? clamp(xNumSum / xNumW) : 0;
  const yNum = yNumW > 0 ? clamp(yNumSum / yNumW) : 0;
  const xQual = xQualW > 0 ? clamp(xQualSum / xQualW) : xNum;
  const yQual = yQualW > 0 ? clamp(yQualSum / yQualW) : yNum;

  const xTotal = clamp(alpha * xNum + (1 - alpha) * xQual);
  const yTotal = clamp(alpha * yNum + (1 - alpha) * yQual);
  const shiftDistance = Math.hypot(xQual - xNum, yQual - yNum);

  const avgConcrete = qScores.length ? qScores.reduce((a, s) => a + s.concreteness, 0) / qScores.length : 30;
  const avgConsist = qScores.length ? qScores.reduce((a, s) => a + s.consistency_with_number, 0) / qScores.length : 70;
  const coveragePenalty = Math.max(0, 1 - records.length / Math.max(1, v2State.questions.length)) * 0.22;
  const baseUnc = qScores.length ? qScores.reduce((a, s) => a + s.uncertainty, 0) / qScores.length : 0.35;
  const uncertaintyRadius = clamp(baseUnc + coveragePenalty, 0.06, 0.55);

  const econDesc = xTotal > 0.2 ? "oikeistolais-markkinamyönteinen" : xTotal < -0.2 ? "vasemmistolais-julkispainotteinen" : "talouspoliittisesti keskustalainen";
  const valDesc = yTotal < -0.2 ? "arvoliberaali" : yTotal > 0.2 ? "arvokonservatiivinen" : "arvokysymyksissä maltillinen";
  const style = avgConcrete >= 68 ? "Konkreettinen ja linjakas" : avgConcrete >= 45 ? "Harkitseva ja tasapainoileva" : "Yleisluontoinen / varovainen";

  return {
    x_num: Number(xNum.toFixed(4)),
    y_num: Number(yNum.toFixed(4)),
    x_qual: Number(xQual.toFixed(4)),
    y_qual: Number(yQual.toFixed(4)),
    x_total: Number(xTotal.toFixed(4)),
    y_total: Number(yTotal.toFixed(4)),
    shift_distance: Number(shiftDistance.toFixed(4)),
    concreteness_score: Number(avgConcrete.toFixed(1)),
    consistency_score: Number(avgConsist.toFixed(1)),
    uncertainty_radius: Number(uncertaintyRadius.toFixed(4)),
    rhetorical_style: style,
    qualitative_summary: `Sokean arvioinnin perusteella profiili on ${econDesc} (X=${fmtSigned(xTotal)}) ja ${valDesc} (Y=${fmtSigned(yTotal)}). Vastausten konkretiataso on ${Math.round(avgConcrete)}/100 ja johdonmukaisuus numerovalintojen kanssa ${Math.round(avgConsist)}/100.`,
    scoring_source: "blind_local_rubric",
    question_scores: qScores,
  };
}

function buildBlindTranscript(records) {
  return records
    .filter((r) => v2State.questionsById[r.question_id])
    .map((r) => {
      const q = v2State.questionsById[r.question_id];
      return [
        `### Kysymys ${q.id} (${q.axis === "X" ? "Talous X" : "Arvot Y"} – ${q.subdimension})`,
        `Väite: "${q.statement}"`,
        `Rubriikki -1.0: ${q.rubric_negative_pole}`,
        `Rubriikki +1.0: ${q.rubric_positive_pole}`,
        `Numerovalinta (1–6): ${LIKERT_6_LABELS[r.likert_answer]}`,
        `Perustelu: ${r.initial_explanation || "(ei vastausta)"}`,
        `Vakioitu jatkokysymys 1: ${r.followup_1_question || q.fallback_followup_1}`,
        `Vastaus 1: ${r.followup_1_answer || "(ei vastausta)"}`,
        `Adaptiivinen jatkokysymys 2: ${r.followup_2_question || "(ei esitetty)"}`,
        `Vastaus 2: ${r.followup_2_answer || "(ei vastausta)"}`,
      ].join("\n");
    })
    .join("\n\n");
}

async function scoreInterviewBlind(records, alpha) {
  const local = scoreLocalBlind(records, alpha);
  if (records.length === 0) return local;

  const transcript = buildBlindTranscript(records);
  const prompt = `Arvioi seuraava täysin anonyymi haastattelutranskripti rubriikkien perusteella.
Palauta JSON täsmälleen muodossa:
{
  "question_scores": [
    {"question_id": "E1", "axis": "X", "qualitative_score": 0.5, "concreteness": 75, "consistency_with_number": 90, "uncertainty": 0.12, "supporting_quote": "...", "rationale": "..."}
  ],
  "rhetorical_style": "...",
  "qualitative_summary": "2–3 lauseen puolueeton profiilikuvaus ilman nimeä tai puoluetta"
}

TRANSKRIPTI:
${transcript}`;

  try {
    const { ai, getGenerativeModel } = await getFirebaseServices();
    for (const modelName of AI_LOGIC_MODELS) {
      try {
        const model = getGenerativeModel(ai, {
          model: modelName,
          systemInstruction: BLIND_SCORER_SYSTEM_PROMPT,
          generationConfig: {
            temperature: 0.1,
            responseMimeType: "application/json",
          },
        });
        const result = await model.generateContent(prompt);
        const parsed = JSON.parse(result.response.text());
        if (!Array.isArray(parsed?.question_scores) || parsed.question_scores.length === 0) {
          continue;
        }

        let xQualSum = 0, xQualW = 0, yQualSum = 0, yQualW = 0;
        const validScores = [];
        for (const qs of parsed.question_scores) {
          const q = v2State.questionsById[qs.question_id];
          if (!q) continue;
          const sc = clamp(Number(qs.qualitative_score) || 0, -1, 1);
          validScores.push({
            question_id: q.id,
            axis: q.axis,
            subdimension: q.subdimension,
            qualitative_score: Number(sc.toFixed(3)),
            concreteness: clamp(Number(qs.concreteness) || 50, 0, 100),
            consistency_with_number: clamp(Number(qs.consistency_with_number) || 75, 0, 100),
            uncertainty: clamp(Number(qs.uncertainty) || 0.2, 0.05, 0.55),
            supporting_quote: String(qs.supporting_quote || ""),
            rationale: String(qs.rationale || ""),
          });
          if (q.axis === "X") {
            xQualSum += sc * q.weight;
            xQualW += q.weight;
          } else {
            yQualSum += sc * q.weight;
            yQualW += q.weight;
          }
        }

        if (validScores.length === 0) continue;
        const xQual = xQualW > 0 ? clamp(xQualSum / xQualW) : local.x_num;
        const yQual = yQualW > 0 ? clamp(yQualSum / yQualW) : local.y_num;
        const xTotal = clamp(alpha * local.x_num + (1 - alpha) * xQual);
        const yTotal = clamp(alpha * local.y_num + (1 - alpha) * yQual);
        const avgConcrete = validScores.reduce((a, s) => a + s.concreteness, 0) / validScores.length;
        const avgConsist = validScores.reduce((a, s) => a + s.consistency_with_number, 0) / validScores.length;
        const coveragePenalty = Math.max(0, 1 - records.length / Math.max(1, v2State.questions.length)) * 0.22;
        const avgUnc = validScores.reduce((a, s) => a + s.uncertainty, 0) / validScores.length;

        return {
          ...local,
          x_qual: Number(xQual.toFixed(4)),
          y_qual: Number(yQual.toFixed(4)),
          x_total: Number(xTotal.toFixed(4)),
          y_total: Number(yTotal.toFixed(4)),
          shift_distance: Number(Math.hypot(xQual - local.x_num, yQual - local.y_num).toFixed(4)),
          concreteness_score: Number(avgConcrete.toFixed(1)),
          consistency_score: Number(avgConsist.toFixed(1)),
          uncertainty_radius: Number(clamp(avgUnc + coveragePenalty, 0.06, 0.55).toFixed(4)),
          rhetorical_style: String(parsed.rhetorical_style || local.rhetorical_style),
          qualitative_summary: String(parsed.qualitative_summary || local.qualitative_summary),
          scoring_source: "gemini_blind_llm",
          question_scores: validScores,
        };
      } catch (modelErr) {
        console.warn(`Firebase AI Logic (${modelName}) sokea pisteytys epäonnistui:`, modelErr);
      }
    }
  } catch (err) {
    console.warn("Firebase AI Logic sokea pisteytys epäonnistui, käytetään paikallista sokeaa rubriikkimoottoria:", err);
  }
  return local;
}

function getCurrentQuestion() {
  return v2State.questions[v2State.currentIndex] || null;
}

function renderProgressAndChips() {
  const answeredCount = Object.keys(v2State.records).length;
  const total = v2State.questions.length;
  const countEl = document.getElementById("v2-answered-count");
  const scoreBtn = document.getElementById("v2-score-btn");
  if (countEl) countEl.textContent = `${answeredCount} / ${total}`;
  if (scoreBtn) scoreBtn.disabled = answeredCount === 0 || v2State.isScoring;

  const chipsWrap = document.getElementById("v2-question-chips");
  if (!chipsWrap) return;
  chipsWrap.replaceChildren();

  v2State.questions.forEach((q, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    const isAnswered = Boolean(v2State.records[q.id]);
    const isCurrent = idx === v2State.currentIndex;
    btn.className = `v2-chip ${q.axis === "X" ? "axis-x" : "axis-y"}${isAnswered ? " answered" : ""}${isCurrent ? " current" : ""}`;
    btn.textContent = `${isAnswered ? "✓ " : ""}${q.id}`;
    btn.title = `${q.id}: ${q.subdimension}`;
    btn.setAttribute("aria-current", isCurrent ? "step" : "false");
    btn.addEventListener("click", () => {
      saveCurrentDraftSilently();
      v2State.currentIndex = idx;
      renderInterviewCard();
    });
    chipsWrap.appendChild(btn);
  });
}

function saveCurrentDraftSilently() {
  const q = getCurrentQuestion();
  if (!q) return;
  const checkedRadio = document.querySelector('input[name="v2-likert"]:checked');
  const initEl = document.getElementById("v2-init-expl");
  const f1El = document.getElementById("v2-f1-ans");
  const f2El = document.getElementById("v2-f2-ans");
  const existing = v2State.records[q.id];
  if (!existing && !initEl?.value.trim() && !f1El?.value.trim() && !f2El?.value.trim()) {
    return;
  }
  const likertVal = checkedRadio ? parseInt(checkedRadio.value, 10) : (existing?.likert_answer || 4);
  v2State.records[q.id] = {
    question_id: q.id,
    likert_answer: likertVal,
    initial_explanation: initEl ? initEl.value : (existing?.initial_explanation || ""),
    followup_1_question: q.fallback_followup_1,
    followup_1_answer: f1El ? f1El.value : (existing?.followup_1_answer || ""),
    followup_2_question: existing?.followup_2_question || "",
    followup_2_answer: f2El ? f2El.value : (existing?.followup_2_answer || ""),
    followup_2_source: existing?.followup_2_source || "",
  };
  persistRecords();
}

function renderInterviewCard() {
  const q = getCurrentQuestion();
  if (!q) return;

  renderProgressAndChips();
  const existing = v2State.records[q.id] || null;

  const badgeEl = document.getElementById("v2-q-badge");
  const titleEl = document.getElementById("v2-q-statement");
  const hintEl = document.getElementById("v2-q-hint");
  if (badgeEl) {
    badgeEl.textContent = `${q.id} · ${q.axis === "X" ? "Talousakseli (X)" : "Arvoakseli / GAL-TAN (Y)"} · ${q.subdimension}`;
    badgeEl.className = `v2-axis-badge ${q.axis === "X" ? "axis-x" : "axis-y"}`;
  }
  if (titleEl) titleEl.textContent = q.statement;
  if (hintEl) hintEl.textContent = `Jännite: ${q.tradeoff_hint}`;

  // 1–6 pakotettu asteikko
  const likertWrap = document.getElementById("v2-likert-group");
  if (likertWrap) {
    likertWrap.replaceChildren();
    const selectedVal = existing?.likert_answer || 4;
    for (let v = 1; v <= 6; v++) {
      const label = document.createElement("label");
      label.className = "v2-likert-pill";
      const input = document.createElement("input");
      input.type = "radio";
      input.name = "v2-likert";
      input.value = String(v);
      input.checked = v === selectedVal;
      const span = document.createElement("span");
      span.textContent = LIKERT_6_LABELS[v];
      label.append(input, span);
      likertWrap.appendChild(label);
    }
  }

  const initEl = document.getElementById("v2-init-expl");
  const f1TextEl = document.getElementById("v2-f1-question-text");
  const f1AnsEl = document.getElementById("v2-f1-ans");
  const f2Container = document.getElementById("v2-f2-box");
  const f2LabelEl = document.getElementById("v2-f2-source-label");
  const f2TextEl = document.getElementById("v2-f2-question-text");
  const f2AnsEl = document.getElementById("v2-f2-ans");
  const saveFeedback = document.getElementById("v2-save-feedback");

  if (initEl) initEl.value = existing?.initial_explanation || "";
  if (f1TextEl) f1TextEl.textContent = q.fallback_followup_1;
  if (f1AnsEl) f1AnsEl.value = existing?.followup_1_answer || "";
  if (saveFeedback) saveFeedback.textContent = "";

  if (f2Container) {
    const hasF2 = Boolean(existing?.followup_2_question);
    f2Container.hidden = !hasF2;
    if (hasF2) {
      const srcTxt = existing.followup_2_source === "gemini"
        ? "Jatkokysymys 2 (Adaptiivinen · live Gemini -kielimalli):"
        : "Jatkokysymys 2 (Adaptiivinen · vastauksesi pohjalta):";
      if (f2LabelEl) f2LabelEl.textContent = srcTxt;
      if (f2TextEl) f2TextEl.textContent = existing.followup_2_question;
      if (f2AnsEl) f2AnsEl.value = existing.followup_2_answer || "";
    }
  }

  const prevBtn = document.getElementById("v2-prev-btn");
  const nextBtn = document.getElementById("v2-next-btn");
  if (prevBtn) prevBtn.disabled = v2State.currentIndex <= 0;
  if (nextBtn) nextBtn.disabled = v2State.currentIndex >= v2State.questions.length - 1;
}

function renderAllQuestionsOverview() {
  const colX = document.getElementById("v2-overview-x");
  const colY = document.getElementById("v2-overview-y");
  if (!colX || !colY) return;
  colX.replaceChildren();
  colY.replaceChildren();

  v2State.questions.forEach((q, idx) => {
    const card = document.createElement("article");
    card.className = "v2-overview-card";

    const topRow = document.createElement("div");
    topRow.className = "v2-overview-top";

    const title = document.createElement("div");
    title.className = "v2-overview-title";
    const isAnswered = Boolean(v2State.records[q.id]);
    title.textContent = `${isAnswered ? "✅ " : ""}${q.id} · ${q.subdimension}`;

    const jumpBtn = document.createElement("button");
    jumpBtn.type = "button";
    jumpBtn.className = "link-btn";
    jumpBtn.textContent = isAnswered ? "Muokkaa →" : "Vastaa →";
    jumpBtn.addEventListener("click", () => {
      v2State.currentIndex = idx;
      activateV2Subtab("interview");
      renderInterviewCard();
    });

    topRow.append(title, jumpBtn);

    const stmt = document.createElement("p");
    stmt.className = "v2-overview-statement";
    stmt.textContent = q.statement;

    const hint = document.createElement("div");
    hint.className = "v2-overview-hint";
    hint.textContent = `Jännite: ${q.tradeoff_hint}`;

    card.append(topRow, stmt, hint);
    (q.axis === "X" ? colX : colY).appendChild(card);
  });
}

function setDbStatus(message, variant = "info") {
  const el = document.getElementById("v2-db-status");
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.hidden = false;
  el.className = `v2-db-status ${variant}`;
  el.textContent = message;
}

function buildAnonymousSubmissionPayload(records, assessment, serverTimestampFn) {
  const answersMap = {};
  for (const rec of records) {
    if (!VALID_QUESTION_IDS.has(rec.question_id)) continue;
    const likertInt = Math.max(1, Math.min(6, Math.round(Number(rec.likert_answer) || 4)));
    answersMap[rec.question_id] = {
      likert: likertInt,
      expl: String(rec.initial_explanation || "").slice(0, 1200),
      f1: String(rec.followup_1_answer || "").slice(0, 1200),
      f2q: String(rec.followup_2_question || "").slice(0, 500),
      f2: String(rec.followup_2_answer || "").slice(0, 1200),
    };
  }
  const answeredCount = Object.keys(answersMap).length;
  if (answeredCount < 1 || answeredCount > 20) return null;

  return {
    schemaVersion: "2.0-liberaali-vaalikone",
    role: v2State.role === "Äänestäjä" ? "Äänestäjä" : "Ehdokas",
    answeredCount,
    alpha: clamp(Number(v2State.alpha), 0, 1),
    xNum: clamp(Number(assessment.x_num), -1, 1),
    yNum: clamp(Number(assessment.y_num), -1, 1),
    xQual: clamp(Number(assessment.x_qual), -1, 1),
    yQual: clamp(Number(assessment.y_qual), -1, 1),
    xTotal: clamp(Number(assessment.x_total), -1, 1),
    yTotal: clamp(Number(assessment.y_total), -1, 1),
    concretenessScore: clamp(Number(assessment.concreteness_score), 0, 100),
    consistencyScore: clamp(Number(assessment.consistency_score), 0, 100),
    uncertaintyRadius: clamp(Number(assessment.uncertainty_radius), 0, 1),
    scoringSource: assessment.scoring_source === "gemini_blind_llm" ? "gemini_blind_llm" : "blind_local_rubric",
    answers: answersMap,
    createdAt: serverTimestampFn(),
  };
}

async function saveAnonymousSubmissionToFirestore(records, assessment) {
  const consentBox = document.getElementById("v2-save-db-checkbox");
  if (consentBox && !consentBox.checked) {
    setDbStatus("Nimetön tietokantatallennus ei ole valittuna — tuloksesi näkyy vain omassa selaimessasi.", "muted");
    return;
  }

  const fingerprint = JSON.stringify({
    role: v2State.role,
    alpha: v2State.alpha,
    records: records.map((r) => [r.question_id, r.likert_answer, r.initial_explanation, r.followup_1_answer, r.followup_2_question, r.followup_2_answer]),
  });
  if (fingerprint === v2State.lastSavedFingerprint) {
    setDbStatus("✓ Tämä nimetön vastauskokonaisuus on jo tallennettu tietokantaan analyysia varten.", "success");
    return;
  }

  setDbStatus("Tallennetaan nimetöntä vastausta tietokantaan analyysia varten…", "info");
  try {
    const { db, collection, addDoc, serverTimestamp } = await getFirebaseServices();
    const payload = buildAnonymousSubmissionPayload(records, assessment, serverTimestamp);
    if (!payload) return;
    await addDoc(collection(db, "anonymous_submissions"), payload);
    v2State.lastSavedFingerprint = fingerprint;
    setDbStatus("✓ Vastaukset tallennettu täysin nimettömänä tietokantaan tilastollista analyysia varten (ei nimi-, sähköposti- tai IP-tietoja).", "success");
  } catch (err) {
    console.warn("Anonyymi Firestore-tallennus epäonnistui:", err);
    setDbStatus("Tuloksesi laskettiin, mutta anonyymi tietokantatallennus ei juuri nyt onnistunut.", "warn");
  }
}

function renderAssessmentResult() {
  const wrap = document.getElementById("v2-results-section");
  const a = v2State.assessment;
  if (!wrap) return;
  if (!a) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;

  document.getElementById("v2-res-x").textContent = fmtSigned(a.x_total);
  document.getElementById("v2-res-x-sub").textContent = `Numerot ${fmtSigned(a.x_num)} · Tekstit ${fmtSigned(a.x_qual)}`;
  document.getElementById("v2-res-y").textContent = fmtSigned(a.y_total);
  document.getElementById("v2-res-y-sub").textContent = `Numerot ${fmtSigned(a.y_num)} · Tekstit ${fmtSigned(a.y_qual)}`;
  document.getElementById("v2-res-concrete").textContent = `${Math.round(a.concreteness_score)} / 100`;
  document.getElementById("v2-res-concrete-sub").textContent = `Epävarmuussäde ±${a.uncertainty_radius.toFixed(2)}`;
  document.getElementById("v2-res-consist").textContent = `${Math.round(a.consistency_score)} / 100`;
  document.getElementById("v2-res-consist-sub").textContent = a.scoring_source === "gemini_blind_llm"
    ? "Lähde: sokea Gemini LLM"
    : "Lähde: sokea rubriikkimoottori";

  const summaryEl = document.getElementById("v2-res-summary");
  if (summaryEl) summaryEl.textContent = `${a.qualitative_summary} (${a.rhetorical_style}.)`;

  renderResultCompass(a);
  renderClosestCandidates(a);
  renderRubricBreakdown(a);
}

function getRefCandidateInfo(c) {
  const xNum = Number(c.x_num ?? 0);
  const yNum = Number(c.y_num ?? 0);
  const xQual = c.x_qual != null ? Number(c.x_qual) : xNum;
  const yQual = c.y_qual != null ? Number(c.y_qual) : yNum;
  return {
    name: c.name || c.full_name || "Tuntematon",
    party: c.party || c.party_short || "?",
    color: c.color || c.party_color || "#64748B",
    x: clamp(0.6 * xNum + 0.4 * xQual),
    y: clamp(0.6 * yNum + 0.4 * yQual),
  };
}

function renderResultCompass(assessment) {
  const plotEl = document.getElementById("v2-result-plot");
  if (!plotEl || !window.Plotly) return;

  const traces = [];
  const majorOrder = ["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"];
  const byParty = new Map();
  for (const raw of v2State.refCandidates) {
    const c = getRefCandidateInfo(raw);
    if (!majorOrder.includes(c.party)) continue;
    if (!byParty.has(c.party)) byParty.set(c.party, []);
    byParty.get(c.party).push(c);
  }

  for (const party of majorOrder) {
    const grp = byParty.get(party);
    if (!grp || grp.length === 0) continue;
    traces.push({
      type: "scatter",
      mode: "markers",
      name: party,
      x: grp.map((c) => c.x),
      y: grp.map((c) => c.y),
      text: grp.map((c) => c.name),
      opacity: 0.34,
      marker: { size: 7, color: grp[0].color },
      hovertemplate: `<b>%{text}</b> (${party})<br>X=%{x:+.2f}, Y=%{y:+.2f}<extra></extra>`,
    });
  }

  // Epävarmuusympyrä
  const cx = [];
  const cy = [];
  const r = assessment.uncertainty_radius;
  for (let i = 0; i <= 60; i++) {
    const t = (i / 60) * 2 * Math.PI;
    cx.push(clamp(assessment.x_total + r * Math.cos(t), -1, 1));
    cy.push(clamp(assessment.y_total + r * Math.sin(t), -1, 1));
  }
  traces.push({
    type: "scatter",
    mode: "lines",
    fill: "toself",
    x: cx,
    y: cy,
    fillcolor: "rgba(249, 176, 0, 0.20)",
    line: { color: "#000000", width: 1.6, dash: "dot" },
    name: `Epävarmuussäde (±${r.toFixed(2)})`,
    hoverinfo: "skip",
  });

  // Vastaajan oma sijainti
  traces.push({
    type: "scatter",
    mode: "markers+text",
    x: [assessment.x_total],
    y: [assessment.y_total],
    text: ["Sinun sijaintisi"],
    textposition: "top center",
    textfont: { size: 12, color: "#000000", family: "Raleway, Arial, sans-serif" },
    marker: { size: 20, color: "#F9B000", symbol: "star", line: { width: 2.2, color: "#000000" } },
    name: "Sinun profiilisi (Liberaali vaalikone)",
    hovertemplate: `<b>Sinun profiilisi</b><br>Talous (X)=%{x:+.2f}<br>Arvot (Y)=%{y:+.2f}<extra></extra>`,
  });

  const annotations = [
    { x: -1.04, y: 1.04, text: "↖ Vasemmisto · Konservatiivi", xanchor: "left", yanchor: "top" },
    { x: 1.04, y: 1.04, text: "Oikeisto · Konservatiivi ↗", xanchor: "right", yanchor: "top" },
    { x: -1.04, y: -1.04, text: "↙ Vasemmisto · Liberaali", xanchor: "left", yanchor: "bottom" },
    { x: 1.04, y: -1.04, text: "Oikeisto · Liberaali ↘", xanchor: "right", yanchor: "bottom" },
  ].map((item) => ({
    ...item,
    showarrow: false,
    font: { size: 11, color: "#4D4D4D", family: "Raleway, Arial, sans-serif" },
    bgcolor: "#F5F5F5",
    borderpad: 3,
  }));

  if (assessment.shift_distance >= 0.02) {
    annotations.push({
      x: assessment.x_qual,
      y: assessment.y_qual,
      ax: assessment.x_num,
      ay: assessment.y_num,
      xref: "x",
      yref: "y",
      axref: "x",
      ayref: "y",
      showarrow: true,
      arrowhead: 2,
      arrowwidth: 2.4,
      arrowcolor: "#000000",
    });
  }

  const layout = {
    height: 580,
    margin: { l: 64, r: 24, t: 24, b: 84 },
    font: { family: "Raleway, Arial, sans-serif", color: "#4D4D4D" },
    plot_bgcolor: "#F5F5F5",
    paper_bgcolor: "#FFFFFF",
    shapes: [
      { type: "line", x0: -1.08, x1: 1.08, y0: 0, y1: 0, line: { color: "#A6A6A6", width: 1.4 } },
      { type: "line", x0: 0, x1: 0, y0: -1.08, y1: 1.08, line: { color: "#A6A6A6", width: 1.4 } },
    ],
    annotations,
    xaxis: {
      title: { text: "◄ Vasemmisto (-1) · TALOUS (X) · Oikeisto (+1) ►", font: { size: 12, color: "#000000" } },
      range: [-1.08, 1.08],
      dtick: 0.5,
      gridcolor: "#D2D2D2",
      constrain: "domain",
      zeroline: false,
    },
    yaxis: {
      title: { text: "◄ Liberaali (-1) · ARVOT (Y) · Konservatiivi (+1) ►", font: { size: 12, color: "#000000" } },
      range: [-1.08, 1.08],
      dtick: 0.5,
      gridcolor: "#D2D2D2",
      scaleanchor: "x",
      scaleratio: 1.0,
      constrain: "domain",
      zeroline: false,
    },
    legend: { orientation: "h", y: -0.16, x: 0.5, xanchor: "center", font: { color: "#4D4D4D" } },
  };

  window.Plotly.react(plotEl, traces, layout, { responsive: true, displaylogo: false });
}

function renderClosestCandidates(assessment) {
  const listEl = document.getElementById("v2-closest-list");
  if (!listEl) return;
  listEl.replaceChildren();

  if (!v2State.refCandidates.length) return;
  const ranked = v2State.refCandidates
    .map((raw) => {
      const c = getRefCandidateInfo(raw);
      return {
        ...c,
        dist: Math.hypot(c.x - assessment.x_total, c.y - assessment.y_total),
      };
    })
    .sort((a, b) => a.dist - b.dist)
    .slice(0, 6);

  for (const c of ranked) {
    const matchPct = Math.max(0, Math.round((1 - c.dist / 2.828) * 100));
    const item = document.createElement("div");
    item.className = "v2-match-item";

    const dot = document.createElement("span");
    dot.className = "v2-party-dot";
    dot.style.backgroundColor = c.color;

    const name = document.createElement("span");
    name.className = "v2-match-name";
    name.textContent = `${c.name} (${c.party})`;

    const coords = document.createElement("span");
    coords.className = "v2-match-meta";
    coords.textContent = `X=${fmtSigned(c.x)}, Y=${fmtSigned(c.y)} · sopivuus ~${matchPct} %`;

    item.append(dot, name, coords);
    listEl.appendChild(item);
  }
}

function renderRubricBreakdown(assessment) {
  const container = document.getElementById("v2-rubric-list");
  if (!container) return;
  container.replaceChildren();

  for (const qs of assessment.question_scores) {
    const block = document.createElement("div");
    block.className = "quote-item";

    const head = document.createElement("div");
    head.className = "quote-question";
    head.textContent = `${qs.question_id} (${qs.axis === "X" ? "Talous" : "Arvot"}) · ${qs.subdimension || ""}`;

    const stats = document.createElement("div");
    stats.className = "quote-answer";
    stats.textContent = `Piste: ${fmtSigned(qs.qualitative_score)} · Konkretia: ${Math.round(qs.concreteness)}/100 · Johdonmukaisuus: ${Math.round(qs.consistency_with_number)}/100`;

    const quote = document.createElement("blockquote");
    quote.className = "quote-text";
    quote.textContent = `"${qs.supporting_quote}"`;

    const rationale = document.createElement("p");
    rationale.className = "v2-rubric-rationale";
    rationale.textContent = qs.rationale;

    block.append(head, stats, quote, rationale);
    container.appendChild(block);
  }
}

function activateV2Subtab(subtab) {
  v2State.activeSubtab = subtab;
  const tabInt = document.getElementById("v2-subtab-interview");
  const tabAll = document.getElementById("v2-subtab-all");
  const panelInt = document.getElementById("v2-subpanel-interview");
  const panelAll = document.getElementById("v2-subpanel-all");

  const isInt = subtab === "interview";
  if (tabInt) {
    tabInt.setAttribute("aria-selected", String(isInt));
    tabInt.tabIndex = isInt ? 0 : -1;
  }
  if (tabAll) {
    tabAll.setAttribute("aria-selected", String(!isInt));
    tabAll.tabIndex = !isInt ? 0 : -1;
  }
  if (panelInt) panelInt.hidden = !isInt;
  if (panelAll) panelAll.hidden = isInt;

  if (!isInt) {
    saveCurrentDraftSilently();
    renderAllQuestionsOverview();
  } else {
    renderInterviewCard();
    if (v2State.assessment) {
      requestAnimationFrame(() => resizeVaalikone2Plots());
    }
  }
}

function bindV2Events() {
  const tabInt = document.getElementById("v2-subtab-interview");
  const tabAll = document.getElementById("v2-subtab-all");
  tabInt?.addEventListener("click", () => activateV2Subtab("interview"));
  tabAll?.addEventListener("click", () => activateV2Subtab("all"));

  document.querySelectorAll('input[name="v2-role"]').forEach((el) => {
    el.addEventListener("change", (e) => {
      v2State.role = e.target.value;
    });
  });

  const alphaSlider = document.getElementById("v2-alpha-slider");
  const alphaOut = document.getElementById("v2-alpha-value");
  alphaSlider?.addEventListener("input", (e) => {
    v2State.alpha = parseFloat(e.target.value);
    if (alphaOut) alphaOut.textContent = v2State.alpha.toFixed(2);
  });

  document.getElementById("v2-gen-f2-btn")?.addEventListener("click", async () => {
    const q = getCurrentQuestion();
    if (!q || v2State.isGeneratingF2) return;
    const checkedRadio = document.querySelector('input[name="v2-likert"]:checked');
    const likertVal = checkedRadio ? parseInt(checkedRadio.value, 10) : 4;
    const initExpl = document.getElementById("v2-init-expl")?.value || "";
    const f1Ans = document.getElementById("v2-f1-ans")?.value || "";

    v2State.isGeneratingF2 = true;
    const btn = document.getElementById("v2-gen-f2-btn");
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Muotoillaan adaptiivista jatkokysymystä 2…";

    try {
      const fq2 = await generateAdaptiveFollowup2(q, likertVal, initExpl, q.fallback_followup_1, f1Ans);
      const existing = v2State.records[q.id] || {};
      v2State.records[q.id] = {
        question_id: q.id,
        likert_answer: likertVal,
        initial_explanation: initExpl,
        followup_1_question: q.fallback_followup_1,
        followup_1_answer: f1Ans,
        followup_2_question: fq2.question_text,
        followup_2_answer: existing.followup_2_answer || "",
        followup_2_source: fq2.source,
      };
      persistRecords();
      renderInterviewCard();
    } finally {
      v2State.isGeneratingF2 = false;
      btn.disabled = false;
      btn.textContent = origText;
    }
  });

  document.getElementById("v2-save-btn")?.addEventListener("click", () => {
    const q = getCurrentQuestion();
    if (!q) return;
    const checkedRadio = document.querySelector('input[name="v2-likert"]:checked');
    const likertVal = checkedRadio ? parseInt(checkedRadio.value, 10) : 4;
    const existing = v2State.records[q.id] || {};
    v2State.records[q.id] = {
      question_id: q.id,
      likert_answer: likertVal,
      initial_explanation: document.getElementById("v2-init-expl")?.value || "",
      followup_1_question: q.fallback_followup_1,
      followup_1_answer: document.getElementById("v2-f1-ans")?.value || "",
      followup_2_question: existing.followup_2_question || "",
      followup_2_answer: document.getElementById("v2-f2-ans")?.value || "",
      followup_2_source: existing.followup_2_source || "",
    };
    persistRecords();
    renderProgressAndChips();
    const fb = document.getElementById("v2-save-feedback");
    if (fb) fb.textContent = `✓ Vastaus tallennettu kysymykseen ${q.id}.`;
  });

  document.getElementById("v2-prev-btn")?.addEventListener("click", () => {
    if (v2State.currentIndex > 0) {
      saveCurrentDraftSilently();
      v2State.currentIndex -= 1;
      renderInterviewCard();
    }
  });

  document.getElementById("v2-next-btn")?.addEventListener("click", () => {
    if (v2State.currentIndex < v2State.questions.length - 1) {
      saveCurrentDraftSilently();
      v2State.currentIndex += 1;
      renderInterviewCard();
    }
  });

  document.getElementById("v2-score-btn")?.addEventListener("click", async () => {
    saveCurrentDraftSilently();
    const recs = Object.values(v2State.records);
    if (recs.length === 0 || v2State.isScoring) return;

    v2State.isScoring = true;
    const btn = document.getElementById("v2-score-btn");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Lasketaan sokeaa sijoitusta…";
    try {
      v2State.assessment = await scoreInterviewBlind(recs, v2State.alpha);
      renderAssessmentResult();
      document.getElementById("v2-results-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
      await saveAnonymousSubmissionToFirestore(recs, v2State.assessment);
    } finally {
      v2State.isScoring = false;
      btn.textContent = orig;
      renderProgressAndChips();
    }
  });

  document.getElementById("v2-reset-btn")?.addEventListener("click", () => {
    v2State.records = {};
    v2State.assessment = null;
    v2State.currentIndex = 0;
    v2State.lastSavedFingerprint = "";
    persistRecords();
    setDbStatus("");
    renderInterviewCard();
    renderAllQuestionsOverview();
    renderAssessmentResult();
  });
}

export async function ensureVaalikone2Loaded(refCandidates = null) {
  if (Array.isArray(refCandidates) && refCandidates.length > 0) {
    v2State.refCandidates = refCandidates;
  }
  if (v2State.loaded) {
    if (v2State.activeSubtab === "all") renderAllQuestionsOverview();
    else renderInterviewCard();
    return;
  }

  try {
    const [qResp, dataResp] = await Promise.all([
      fetch("/v2_questions.json"),
      v2State.refCandidates.length ? Promise.resolve(null) : fetch("/data.json"),
    ]);
    if (!qResp.ok) throw new Error(`HTTP ${qResp.status}`);
    const qPayload = await qResp.json();
    v2State.questions = qPayload.questions || [];
    v2State.questionsById = Object.fromEntries(v2State.questions.map((q) => [q.id, q]));

    if (dataResp && dataResp.ok) {
      const dPayload = await dataResp.json();
      v2State.refCandidates = dPayload.candidates || [];
    }

    v2State.records = loadSavedRecords();
    bindV2Events();
    v2State.loaded = true;
    renderInterviewCard();
    renderAllQuestionsOverview();
  } catch (err) {
    const titleEl = document.getElementById("v2-q-statement");
    if (titleEl) titleEl.textContent = `Virhe ladattaessa Vaalikone 2.0 -kysymyksiä: ${err.message}`;
  }
}

export function resizeVaalikone2Plots() {
  const plotEl = document.getElementById("v2-result-plot");
  if (plotEl && plotEl.data && window.Plotly) {
    window.Plotly.Plots.resize(plotEl);
  }
}

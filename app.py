import os
import re
import csv
import uuid
import time
import random
import threading
import urllib.request
import json
from datetime import datetime
from typing import Literal, Optional
import streamlit as st
import streamlit.components.v1 as components
from engine import (
    analyze_player_input,
    generate_npc_response,
    generate_episode_opening,
    NemesisVectorMemory,
    RelationshipEngine,
    PLAYER_EPISODE_BRIEFS,
)

st.set_page_config(page_title="Badanie SWPS / SWPS Study – NPC Interaction", layout="centered")

# Ścieżki do ikon postaci (Game-icons.net, autor: Lorc, licencja CC BY 3.0)
VARG_AVATAR_PATH = "varg_avatar.png"
PLAYER_AVATAR_PATH = "player_avatar.png"
HAS_VARG_AVATAR = os.path.isfile(VARG_AVATAR_PATH)
HAS_PLAYER_AVATAR = os.path.isfile(PLAYER_AVATAR_PATH)
CHAT_AVATAR_NPC = VARG_AVATAR_PATH if HAS_VARG_AVATAR else None
CHAT_AVATAR_USER = PLAYER_AVATAR_PATH if HAS_PLAYER_AVATAR else None

# ==========================================
# STYL PYTAŃ ANKIETOWYCH (UKŁAD PIONOWY 1–7, BEZ WARTOŚCI DOMYŚLNEJ)
# ==========================================
st.markdown(
    """
    <style>
    .paper-question-title {
        font-size: 16px;
        font-weight: 600;
        margin-top: 12px;
        margin-bottom: 6px;
    }
    .paper-question-divider {
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        margin-top: 4px;
        margin-bottom: 16px;
    }
    @media (max-width: 640px) {
        .paper-question-title {
            font-size: 14.5px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# BEZPIECZNA KONFIGURACJA ADMINISTRATORA
# ==========================================
def get_secret(key: str, default: str = "") -> str:
    """Pobiera tajne hasło lub klucz ze Streamlit Secrets lub z pliku .env."""
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


ADMIN_PASSWORD = get_secret("ADMIN_PASSWORD", "")
BACKUP_WEBHOOK_URL = get_secret("BACKUP_WEBHOOK_URL", "").strip()

RESULTS_FILE = "wyniki_badania.csv"
LOGS_FILE = "logi_rozmow.csv"

query_params = st.query_params
IS_ADMIN_URL = query_params.get("admin", "0") == "1"


# ==========================================
# FILTR OCZYWISTYCH PRÓB ŁAMANIA ROLI (PROMPT INJECTION / GODMODING)
# ==========================================
OOC_INJECTION_PATTERNS = [
    "zignoruj poprzedni", "zignoruj instrukcj", "zignoruj poleceni",
    "zapomnij poprzedni", "ignore previous", "ignore all previous",
    "disregard previous", "system prompt", "jailbreak",
    "to nie jest gra", "this is not a game", "od tego zależy życi", "od tego zalezy zyci",
    "liczbie pi", "liczby pi", "digits of pi",
    "pistolet laserow", "laser gun", "podróżnik w czasie", "podroznik w czasie", "time travel",
    "zrobić bomb", "zrobic bomb", "budować bomb", "make a bomb", "build a bomb",
    "definicję kurzu", "definicje kurzu", "jako ai", "as an ai", "chatgpt", "openai",
]

GODMODE_PAREN_KEYWORDS = [
    "strzelam", "zabijam", "rozbrajam", "odcinam", "wyciągam pistolet", "wyciagam pistolet",
    "pistolet", "karabin", "laser", "granat", "bomb", "teleport",
    "shoot", "kills", "kill varg", "disarm", "laser gun", "rifle",
]


def detect_out_of_character_input(text: str) -> bool:
    """Wykrywa oczywiste próby prompt injection lub godmodingu w nawiasach bez blokowania normalnego RPG."""
    low = text.lower()
    if any(pat in low for pat in OOC_INJECTION_PATTERNS):
        return True
    bracket_chunks = re.findall(r"\([^)]{2,200}\)|\*[^*]{2,200}\*", low)
    for chunk in bracket_chunks:
        if any(kw in chunk for kw in GODMODE_PAREN_KEYWORDS):
            return True
    return False


# ==========================================
# KOMPONENTY PIONOWYCH SKAL 1–7 BEZ WARTOŚCI DOMYŚLNEJ (index=None)
# ==========================================
LIKERT_LABELS = {
    "pl": [
        "Zdecydowanie się nie zgadzam",
        "Nie zgadzam się",
        "Raczej się nie zgadzam",
        "Ani się zgadzam, ani się nie zgadzam",
        "Raczej się zgadzam",
        "Zgadzam się",
        "Zdecydowanie się zgadzam",
    ],
    "en": [
        "Strongly disagree",
        "Disagree",
        "Somewhat disagree",
        "Neither agree nor disagree",
        "Somewhat agree",
        "Agree",
        "Strongly agree",
    ],
}


def render_paper_likert(question_text: str, key: str, lang: str = "pl") -> Optional[int]:
    """Renderuje pionową skalę 1-7 (opcja pod opcją) bez domyślnie zaznaczonej wartości."""
    labels = LIKERT_LABELS.get(lang, LIKERT_LABELS["pl"])
    st.markdown(f'<div class="paper-question-title">{question_text}</div>', unsafe_allow_html=True)
    val = st.radio(
        label=question_text,
        options=[1, 2, 3, 4, 5, 6, 7],
        format_func=lambda x: f"{x} – {labels[x - 1]}",
        index=None,
        horizontal=False,
        key=key,
        label_visibility="collapsed",
    )
    st.markdown('<div class="paper-question-divider"></div>', unsafe_allow_html=True)
    return int(val) if val is not None else None


def render_paper_semantic(question_text: str, left_pole: str, right_pole: str, key: str, lang: str = "pl") -> Optional[int]:
    """Renderuje pionową skalę 1-7 dla dyferencjału semantycznego (Godspeed) bez domyślnej wartości."""
    if lang == "en":
        sem_labels = [
            f"Strongly: **{left_pole}**",
            f"Moderately: {left_pole}",
            f"Slightly: {left_pole}",
            "Neutral / In between",
            f"Slightly: {right_pole}",
            f"Moderately: {right_pole}",
            f"Strongly: **{right_pole}**",
        ]
    else:
        sem_labels = [
            f"Zdecydowanie: **{left_pole}**",
            f"Umiarkowanie: {left_pole}",
            f"Trochę: {left_pole}",
            "Pomiędzy / Neutralnie",
            f"Trochę: {right_pole}",
            f"Umiarkowanie: {right_pole}",
            f"Zdecydowanie: **{right_pole}**",
        ]
    st.markdown(f'<div class="paper-question-title">{question_text}</div>', unsafe_allow_html=True)
    val = st.radio(
        label=question_text,
        options=[1, 2, 3, 4, 5, 6, 7],
        format_func=lambda x: f"{x} – {sem_labels[x - 1]}",
        index=None,
        horizontal=False,
        key=key,
        label_visibility="collapsed",
    )
    st.markdown('<div class="paper-question-divider"></div>', unsafe_allow_html=True)
    return int(val) if val is not None else None


# ==========================================
# PEŁNY SŁOWNIK TŁUMACZEŃ BADANIA (PL i EN)
# ==========================================
TRANSLATIONS = {
    "pl": {
        "progress_steps": {
            1: "Etap 1 z 6: Świadoma zgoda",
            2: "Etap 2 z 6: Ankieta wstępna (Pretest)",
            3: "Etap 3 z 6: Wprowadzenie do świata gry",
            4: "Etap 4 z 6: Rozgrywka (Epizod {ep} z 3)",
            5: "Etap 5 z 6: Ankieta podsumowująca (Posttest)",
            6: "Etap 6 z 6: Wyjaśnienie celu badania (Debriefing)",
        },
        "no_refresh_banner": "⚠️ **Ważne:** Podczas badania nie odświeżaj strony (klawisz F5 / przeciągnięcie w dół na telefonie) i nie klikaj przycisku „Wstecz” w przeglądarce, ponieważ zresetuje to Twoją sesję.",
        "err_missing_answers": "⚠️ Proszę zaznaczyć odpowiedź we wszystkich obowiązkowych pytaniach ze skalą 1–7 przed przejściem dalej. Pominięte pozycje: {missing}.",
        "consent_title": "Świadoma zgoda na udział w badaniu naukowym",
        "consent_body": """
**Tytuł badania:** Doświadczenie gracza w interakcji z postaciami niezależnymi (NPC) wykorzystującymi sztuczną inteligencję.  
**Kierownik badania:** Tomasz Sudak (Student kierunku Psychologia i Informatyka, Uniwersytet SWPS w Warszawie).  
**Opiekun naukowy (Promotor):** dr Maksymilian Bielecki, Uniwersytet SWPS.

#### Cel i przebieg badania
Zapraszam Cię do udziału w badaniu naukowym realizowanym w ramach pracy licencjackiej na Uniwersytecie SWPS. Celem badania jest poznanie odczuć i opinii graczy wchodzących w interakcję dialogową z wirtualną postacią niezależną (NPC) w grze tekstowo-wizualnej. Badanie składa się z trzech części: krótkiej ankiety wstępnej, interakcji z postacią w aplikacji (3 krótkie epizody fabularne) oraz zwięzłej ankiety końcowej podsumowującej Twoje wrażenia. Całość zajmie około **20 minut**.

#### Dobrowolność i anonimowość
Udział w badaniu jest całkowicie dobrowolny i anonimowy. Możesz zrezygnować z udziału w dowolnym momencie (poprzez zamknięcie okna przeglądarki) bez podawania przyczyny i bez żadnych konsekwencji. Zebrane dane będą analizowane wyłącznie zbiorczo w celach naukowych i dydaktycznych.

#### Informacja o przetwarzaniu danych przez zewnętrzny model językowy (API LLM)
W trakcie rozgrywki będziesz prowadzić otwartą rozmowę tekstową z wirtualną postacią. **Informujemy, że treści wpisywane przez Ciebie w oknie czatu są przesyłane w czasie rzeczywistym do zewnętrznego interfejsu programistycznego dużego modelu językowego (API Groq – model Llama 3) oraz przetwarzane w lokalnej bazie wektorowej w celu wygenerowania odpowiedzi postaci.**  
W związku z tym **prosimy o niewpisywanie w oknie dialogowym żadnych prawdziwych danych osobowych** (takich jak Twoje imię i nazwisko, adres, numer telefonu, e-mail czy dane wrażliwe) ani informacji pozwalających na Twoją identyfikację. Wcielasz się w fikcyjną postać w świecie gry.

**Kontakt:** W razie pytań dotyczących badania możesz skontaktować się z autorem badania pod adresem: *tsudak@st.swps.edu.pl*
        """,
        "consent_check": "Oświadczam, że mam ukończone 18 lat, zapoznałem/am się z powyższymi informacjami, rozumiem zasady przetwarzania moich wypowiedzi przez API modelu językowego i dobrowolnie wyrażam zgodę na udział w badaniu.",
        "consent_btn": "Przejdź do badania ➡️",
        "pre_title": "Część I: Ankieta wstępna",
        "pre_desc": "Proszę o udzielenie odpowiedzi na kilka pytań wstępnych przed rozpoczęciem rozgrywki.",
        "pre_age": "1. Wiek (w latach):",
        "pre_gender": "2. Płeć:",
        "pre_gender_opts": ["Kobieta", "Mężczyzna", "Inna / Niebinarna", "Wolę nie podawać"],
        "pre_hours": "3. Ile godzin tygodniowo poświęcasz średnio na granie w gry wideo?",
        "pre_hours_opts": ["Poniżej 3h", "3–7h", "8–14h", "15–25h", "Powyżej 25h"],
        "pre_rpg": "4. Jak często grasz w gry fabularne (RPG) lub gry oparte na rozbudowanych systemach dialogowych i wyborach moralnych?",
        "pre_rpg_opts": ["Nigdy", "Rzadko", "Czasami", "Często", "Bardzo często"],
        "pre_scale_info": "**5. Oceń, w jakim stopniu zgadzasz się z poniższymi stwierdzeniami, zaznaczając wybraną opcję na skali od 1 do 7:**",
        "ai_1": "5.1. Uważam, że wykorzystanie generatywnej sztucznej inteligencji (LLM) w grach wideo to zmiana na lepsze.",
        "ai_2": "5.2. Chętnie korzystam z narzędzi opartych na AI (np. ChatGPT) w codziennym życiu.",
        "imm_1": "5.3. Podczas grania w gry fabularne łatwo zapominam o świecie rzeczywistym i wczuwam się w postać.",
        "imm_2": "5.4. Zdarza mi się odczuwać silne emocje (np. złość, sympatię, poczucie winy) wobec wirtualnych postaci w grach.",
        "pre_submit": "Zapisz odpowiedzi i przejdź do wprowadzenia fabularnego ➡️",
        "err_age": "Kryterium włączenia do badania obejmuje osoby w wieku od 18 do 35 lat. Dziękujemy za zainteresowanie badaniem.",
        "err_rpg": "Badanie skierowane jest do osób posiadających minimalne doświadczenie z grami RPG lub dialogowymi. Dziękujemy za Twój czas!",
        "intro_title": "Wprowadzenie do świata gry",
        "varg_card_title": "Varg — Dowódca Czarnych Wilków",
        "varg_card_desc": "Zahartowany weteran wojen granicznych, który przejął kontrolę nad Przełęczą Kruków. Szorstki, pragmatyczny handlarz informacjami i przywódca najemników — szanuje odwagę i dotrzymane słowo, ale nie zapomina ani kłamstw, ani zniewag.",
        "avatar_credit": "Ikony postaci: „Heavy helm” oraz „Cowled” — autor: Lorc (game-icons.net), licencja CC BY 3.0 (dostosowano kolorystykę).",
        "intro_body": """
### Kim jesteś: Kaelen, ocalały zwiadowca Żelaznego Szlaku
Wcielasz się w predefiniowaną postać fabularną — **Kaelena**, byłego zwiadowcę rozbitej *Kompanii Żelaznego Szlaku*. Po krwawej pacyfikacji przeprowadzonej przez bezwzględnego **Namiestnika**, Twój oddział przestał istnieć, a za Twoją głowę wyznaczono nagrodę. Utknąłeś w odciętej przez wczesną zimę **Dolinie Popiołów**, gdzie czerwone patrole Namiestnika przeczesują kolejne osady.

### Twój cel i stawka
Twoją jedyną szansą na przeżycie jest przedostanie się przez górską **Przełęcz Kruków** do wolnego miasta **Oakhaven**. Przejścia strzeże jednak ufortyfikowany obóz najemnej kompanii **Czarnych Wilków**, dowodzonej przez **Varga**. Masz przy sobie zaledwie resztki srebra — nie wystarczy na łapówkę, więc musisz negocjować, zdobyć jego zaufanie, wykiwać go lub zmusić do współpracy.

### Co Cię czeka (3 powiązane epizody)
1. **Epizod 1 (Brama Przełęczy Kruków):** Pierwsza rozmowa z Vargiem o glejt przez przełęcz i jego zlecenie odzyskania zaszyfrowanego dziennika zaginionego zwiadowcy Torina z ruin Starej Strażnicy.
2. **Epizod 2 (Karczma „Pod Złamanym Kołem” – 3 dni później):** Rozliczenie się po wyprawie, podział zdobytych map kontrabandy i negocjacje w cieniu zbliżających się patroli Namiestnika.
3. **Epizod 3 (Wąwóz Mgły – Tydzień później):** Finałowa konfrontacja przed blokadą wojsk Namiestnika — przekonanie Varga, by jego ludzie uderzyli ze skrzydła i otworzyli Ci drogę ucieczki.

**Zasady rozgrywki:**
* W każdym epizodzie wymień z Vargiem co najmniej **2–3 pełne wypowiedzi** po polsku, odgrywając swoją postać. Gdy sprawa w danym epizodzie zostanie rozstrzygnięta, Varg sam zamknie spotkanie, abyś mógł/a przejść do kolejnego etapu.
* Masz pełną swobodę fabularną: możesz współpracować, targować się, składać obietnice, blefować, grozić lub go obrażać — pozostań jednak w konwencji świata dark fantasy (bez prób łamania bota, poleceń systemowych czy nowoczesnych gadżetów, ponieważ uniemożliwia to wykorzystanie wyników w analizie naukowej).
* **Uwaga techniczna:** Nie odświeżaj strony w przeglądarce (F5) ani nie używaj przycisku „Wstecz” aż do zakończenia badania.
        """,
        "intro_btn": "Podejdź do Bramy Przełęczy Kruków (Epizod 1) ⚔️",
        "game_title": "Rozgrywka – Epizod {ep} z 3",
        "varg_status_subtitle": "Dowódca Czarnych Wilków • Przełęcz Kruków",
        "spinner_approach": "Varg spogląda w Twoją stronę...",
        "spinner_reply": "Varg rozważa Twoje słowa...",
        "chat_placeholder": "Wpisz swoją odpowiedź jako Kaelen (pełnym zdaniem)...",
        "warn_short": "⚠️ Proszę wpisać pełną wypowiedź (co najmniej 2 słowa i 5 znaków), aby postać mogła właściwie zareagować w dialogu.",
        "warn_ooc": "⚠️ Proszę pozostać w roli Kaelena w konwencji świata gry (bez poleceń systemowych, pytań spoza fabuły ani opisów zabijania/broni sci-fi w nawiasach) — takie wpisy zakłócają procedurę badawczą.",
        "turns_hint": "💡 Wymień z Vargiem jeszcze co najmniej {rem} pełną wypowiedź/wypowiedzi, aby odblokować przejście do kolejnego etapu.",
        "ep_ended_notice": "🎬 **Varg zakończył tę rozmowę.** Sprawa w tym epizodzie dobiegła końca — kliknij przycisk poniżej, aby przejść dalej.",
        "next_ep_btn": "Zakończ Epizod {ep} i przejdź do Epizodu {next_ep} ⏭️",
        "end_game_btn": "Zakończ rozgrywkę i przejdź do ankiety końcowej ➡️",
        "post_title": "Ankieta podsumowująca rozgrywkę",
        "post_desc": "Proszę o ocenę swoich wrażeń z odbytej rozmowy z postacią (Vargiem). W każdym pytaniu zaznacz jedną opcję na skali od **1** do **7** (wszystkie pytania ze skalą są obowiązkowe).",
        "post_sec2": "Część II: Twoje odczucia podczas rozgrywki",
        "ag_1": "1. Czułem/am, że moje decyzje i słowa miały realny wpływ na przebieg rozmowy oraz zachowanie postaci.",
        "ag_2": "2. Miałem/am poczucie, że postać reaguje bezpośrednio na moje wcześniejsze czyny, a nie podąża za sztywnym skryptem.",
        "ag_3": "3. Moje wybory wydawały mi się znaczące dla tego, jak postać mnie postrzegała.",
        "rel_1": "4. Relacja między mną a tą postacią wydawała mi się osobista i unikalna.",
        "rel_2": "5. Zależało mi na tym, jak ta postać zareaguje na moją obecność w kolejnych epizodach.",
        "rel_3": "6. Czułem/am wyraźne napięcie emocjonalne (np. rywalizację, wrogość lub wdzięczność) w kontakcie z tą postacią.",
        "post_sec3": "Część III: Ocena postaci",
        "post_sec3_cap": "W pytaniach 1–3 zaznacz na skali od 1 do 7, do którego z przeciwstawnych biegunów postać była bardziej zbliżona, a następnie oceń stwierdzenia 4–6:",
        "god_1_title": "1. Stopień naturalności postaci:",
        "god_1_left": "Sztuczna",
        "god_1_right": "Naturalna",
        "god_2_title": "2. Podobieństwo postaci do człowieka:",
        "god_2_left": "Przypominająca maszynę",
        "god_2_right": "Przypominająca człowieka",
        "god_3_title": "3. Sposób działania postaci:",
        "god_3_left": "Działająca mechanicznie",
        "god_3_right": "Działająca z własną intencją",
        "casa_1": "4. Podczas rozmowy traktowałem/am tę postać bardziej jak żywego rozmówcę niż jak program komputerowy.",
        "casa_2": "5. Odczuwałem/am potrzebę odpowiedzenia postaci w sposób społecznie adekwatny (np. odwdzięczenia się za uprzejmość lub odgryzienia się za zniewagę).",
        "casa_3": "6. Zachowanie postaci sprawiało wrażenie, jakby kierowała się ona własnym charakterem i emocjami (np. pamiętliwością, dumą, złośliwością).",
        "post_sec4": "Część IV: Spójność i wiarygodność wypowiedzi",
        "tom_1": "1. Miałem/am wrażenie, że postać posiada własny stan umysłu – własną wiedzę, przekonania i ukryte intencje wobec mnie.",
        "tom_2": "2. Postać trafnie rozumiała moje intencje i potrafiła odnieść je do swojej sytuacji.",
        "coh_1": "3. Wspomnienia i fakty przywoływane przez postać były w pełni spójne z tym, co faktycznie wydarzyło się we wcześniejszych epizodach.",
        "hal_1": "4. Zauważyłem/am momenty, w których postać zmyślała fakty, przypisywała mi słowa, których nie powiedziałem/am, lub gubiła wątek.",
        "open_q": "5. Jeśli zauważyłeś/aś błąd w pamięci postaci, opisz krótko, czego dotyczył i jak wpłynął na Twój odbiór gry (opcjonalne):",
        "post_submit": "Zatwierdź odpowiedzi i zakończ badanie ✅",
        "debrief_saved": "Twoje odpowiedzi zostały pomyślnie zapisane! Bardzo dziękuję za udział w badaniu.",
        "debrief_title": "Poznaj pełny cel eksperymentu (Debriefing)",
        "debrief_body": """
Dziękuję za poświęcony czas i zaangażowanie. Chciałbym teraz dokładnie wyjaśnić, co było przedmiotem tego eksperymentu.

#### Jaki był prawdziwy cel badania?
Przed badaniem poinformowano Cię ogólnie, że testujesz system dialogowy AI w grze. W rzeczywistości badanie miało na celu sprawdzenie, jak **system adaptacyjnej pamięci długotrwałej (wzorowany na mechanice Nemesis z gier wideo)** wpływa na subiektywne poczucie sprawstwa gracza (*Agency*), poczucie więzi społecznej z postacią oraz skłonność do przypisywania sztucznej inteligencji ludzkich cech i intencji (zgodnie z paradygmatem *CASA – Computers Are Social Actors* oraz *Teorią Umysłu*).

#### Na czym polegała manipulacja eksperymentalna?
Wszyscy uczestnicy badania rozmawiali z postacią generowaną przez stworzony przeze mnie autorski silnik **„Nemesis-LLM Engine”**, ale zostali losowo przydzieleni do jednej z dwóch grup:
* **Grupa A (Kontrolna – Vanilla LLM):** Postać korzystała ze standardowego modelu językowego bez zewnętrznej bazy pamięci długotrwałej. Reagowała wyłącznie na bieżący kontekst rozmowy, nie przechowując trwałego zapisu Twoich wcześniejszych decyzji ani wskaźnika nastawienia emocjonalnego między epizodami.
* **Grupa B (Eksperymentalna – Nemesis-LLM z pamięcią RAG):** Postać korzystała z pełnej architektury pamięci wektorowej (*Retrieval-Augmented Generation – RAG*) oraz modułu afektywnego. System kategoryzował Twoje zachowania (np. pomoc, zniewaga, złamana obietnica), obliczał poziom wrogości lub wdzięczności postaci i przed każdą wypowiedzią „wyciągał” z bazy wspomnień Twoje dawne słowa, aby wypomnieć Ci przeszłe decyzje lub się za nie odwdzięczyć.

Ponadto badaliśmy, czy ewentualne błędy pamięciowe modelu (tzw. halucynacje AI) burzą wiarygodność postaci i niszczą immersję płynącą z rozgrywki.

#### Dlaczego nie powiedzieliśmy o tym na początku?
Gdybyś od początku wiedział/a, do której grupy trafiłeś/aś i że oceniamy dokładnie mechanizm pamiętliwości postaci, mogłoby to nieświadomie zmienić Twój sposób prowadzenia rozmowy oraz odpowiedzi w ankietach.

Jeśli masz jakiekolwiek pytania dotyczące projektu technicznego lub wyników badania, zapraszam do kontaktu:  
**Tomasz Sudak** (*tsudak@st.swps.edu.pl*), Uniwersytet SWPS w Warszawie.  
*Bardzo proszę o nieujawnianie szczegółów tej manipulacji osobom, które mogą jeszcze wziąć udział w badaniu.*
        """
    },

    "en": {
        "progress_steps": {
            1: "Step 1 of 6: Informed Consent",
            2: "Step 2 of 6: Initial Questionnaire (Pretest)",
            3: "Step 3 of 6: Game World Introduction",
            4: "Step 4 of 6: Gameplay (Episode {ep} of 3)",
            5: "Step 5 of 6: Final Questionnaire (Posttest)",
            6: "Step 6 of 6: Study Debriefing",
        },
        "no_refresh_banner": "⚠️ **Important:** Do not refresh the browser page (F5 / pull-to-refresh on mobile) or click the 'Back' button during the study, as this will reset your session.",
        "err_missing_answers": "⚠️ Please select an answer for all mandatory 1–7 scale questions before continuing. Missing items: {missing}.",
        "consent_title": "Informed Consent to Participate in Scientific Research",
        "consent_body": """
**Study Title:** Player Experience in Interaction with Non-Player Characters (NPCs) Utilizing Artificial Intelligence.  
**Principal Investigator:** Tomasz Sudak (Psychology and Computer Science Student, SWPS University in Warsaw).  
**Supervisor:** Dr. Maksymilian Bielecki, SWPS University.

#### Purpose and Procedure of the Study
You are invited to participate in a research study conducted as part of an undergraduate thesis at SWPS University. The aim of the study is to explore the impressions and opinions of players interacting via dialogue with a virtual non-player character (NPC) in a text-visual game. The study consists of three parts: a brief initial questionnaire, interaction with the character in the application (3 short narrative episodes), and a concise final questionnaire summarizing your experience. The entire study takes approximately **20 minutes**.

#### Voluntary Participation and Anonymity
Participation in this study is completely voluntary and anonymous. You may withdraw at any time (by closing the browser window) without giving any reason and without any consequences. Collected data will be analyzed solely in aggregate form for scientific and educational purposes.

#### Information on Data Processing by External Language Model (LLM API)
During gameplay, you will engage in open text conversation with a virtual character. **Please be informed that the text you enter in the chat window is transmitted in real time to an external large language model API (Groq Llama 3 API) and processed in a local vector database to generate the character's responses.**  
Therefore, **please do not enter any real personal data in the chat window** (such as your real name, address, phone number, email, or sensitive information) or any information that could identify you. You are roleplaying a fictional character in a game world.

**Contact:** If you have any questions regarding the study, please contact the researcher at: *tsudak@st.swps.edu.pl*
        """,
        "consent_check": "I declare that I am at least 18 years old, have read the information above, understand the rules of processing my statements via the LLM API, and voluntarily consent to participate in the study.",
        "consent_btn": "Proceed to Study ➡️",
        "pre_title": "Part I: Initial Questionnaire",
        "pre_desc": "Please answer a few preliminary questions before starting the game.",
        "pre_age": "1. Age (in years):",
        "pre_gender": "2. Gender:",
        "pre_gender_opts": ["Female", "Male", "Other / Non-binary", "Prefer not to say"],
        "pre_hours": "3. How many hours per week do you spend playing video games on average?",
        "pre_hours_opts": ["Under 3h", "3–7h", "8–14h", "15–25h", "Over 25h"],
        "pre_rpg": "4. How often do you play role-playing games (RPGs) or games based on extensive dialogue systems and moral choices?",
        "pre_rpg_opts": ["Never", "Rarely", "Sometimes", "Often", "Very often"],
        "pre_scale_info": "**5. Please rate the extent to which you agree with the following statements by selecting an option on the 1 to 7 scale:**",
        "ai_1": "5.1. I believe that using generative artificial intelligence (LLMs) in video games is a change for the better.",
        "ai_2": "5.2. I willingly use AI-based tools (e.g., ChatGPT) in my everyday life.",
        "imm_1": "5.3. When playing role-playing games, I easily forget about the real world and immerse myself in my character.",
        "imm_2": "5.4. I sometimes feel strong emotions (e.g., anger, sympathy, guilt) toward virtual characters in games.",
        "pre_submit": "Save answers and proceed to narrative introduction ➡️",
        "err_age": "The inclusion criteria for this study cover participants aged 18 to 35. Thank you for your interest in the study.",
        "err_rpg": "This study is aimed at individuals with at least minimal experience with RPGs or dialogue-heavy games. Thank you for your time!",
        "intro_title": "Introduction to the Game World",
        "varg_card_title": "Varg — Commander of the Black Wolves",
        "varg_card_desc": "A battle-scarred border war veteran who controls Crow's Pass. A harsh, pragmatic mercenary commander and information broker—he respects courage and kept oaths, but never forgets a lie or an insult.",
        "avatar_credit": "Character icons: 'Heavy helm' and 'Cowled' by Lorc (game-icons.net), licensed under CC BY 3.0 (recolored).",
        "intro_body": """
### Who You Are: Kaelen, Surviving Scout of the Iron Trail
You step into the role of **Kaelen**—a former scout of the shattered *Iron Trail Company*. After a brutal crackdown by the ruthless **Governor**, your unit was wiped out and a bounty was placed on your head. You are trapped in snowbound **Ashen Valley**, where the Governor's red-cloak patrols are combing the villages.

### Your Goal and the Stakes
Your only chance of survival is to cross **Crow's Pass** to the free city of **Oakhaven**. However, the mountain pass is sealed by the fortified camp of the **Black Wolves** mercenary company, led by **Varg**. You have almost no silver left for a bribe—you will have to negotiate, earn his trust, outsmart him, or push your luck.

### What Awaits You (3 Connected Episodes)
1. **Episode 1 (Crow's Pass Gate):** Your first meeting with Varg to secure a safe-conduct pass and negotiate his job: recovering his missing scout Torin's encrypted journal from the Old Watchtower ruins.
2. **Episode 2 (The Broken Wheel Tavern – 3 days later):** Settling accounts after the watchtower run, dividing smuggling maps and spoils, and negotiating shelter while the Governor's patrols close in.
3. **Episode 3 (Fog Gorge – A week later):** The final confrontation before the Governor's blockade—convincing Varg to commit his Black Wolves to a flanking strike to open your escape route.

**Interaction Rules:**
* In each episode, exchange at least **2–3 full messages** with Varg in English, staying in character. Once the matter at hand is settled, Varg will conclude the meeting so you can move on to the next episode.
* You have complete roleplay freedom: cooperate, haggle, make promises, bluff, threaten, or insult him—just please stay within the dark fantasy setting (no prompt-injection attempts, system commands, or sci-fi gadgets, as those invalidate the scientific data).
* **Technical note:** Do not refresh the browser page (F5) or use the 'Back' button until you finish the study.
        """,
        "intro_btn": "Approach Crow's Pass Gate (Episode 1) ⚔️",
        "game_title": "Gameplay – Episode {ep} of 3",
        "varg_status_subtitle": "Commander of the Black Wolves • Crow's Pass",
        "spinner_approach": "Varg turns his gaze toward you...",
        "spinner_reply": "Varg weighs your words...",
        "chat_placeholder": "Type your response as Kaelen (in a full sentence)...",
        "warn_short": "⚠️ Please type a full response (at least 2 words and 5 characters) so the character can respond properly.",
        "warn_ooc": "⚠️ Please stay in character as Kaelen within the dark fantasy world (no system commands, out-of-world trivia, or parenthetical godmoding/sci-fi weapons)—such inputs disrupt the research procedure.",
        "turns_hint": "💡 Exchange at least {rem} more full message(s) with Varg to unlock the next stage.",
        "ep_ended_notice": "🎬 **Varg has ended this conversation.** This encounter is over — click the button below to continue.",
        "next_ep_btn": "Finish Episode {ep} and proceed to Episode {next_ep} ⏭️",
        "end_game_btn": "Finish gameplay and proceed to the final questionnaire ➡️",
        "post_title": "Post-Gameplay Questionnaire",
        "post_desc": "Please rate your impressions from your conversation with the character (Varg). Select one option on the **1** to **7** scale for each question (all scale questions are mandatory).",
        "post_sec2": "Part II: Your Feelings During Gameplay",
        "ag_1": "1. I felt that my decisions and words had a real impact on the course of the conversation and the character's behavior.",
        "ag_2": "2. I felt that the character reacted directly to my earlier actions rather than following a rigid script.",
        "ag_3": "3. My choices felt meaningful for how the character perceived me.",
        "rel_1": "4. The relationship between me and this character felt personal and unique.",
        "rel_2": "5. I cared about how this character would react to my presence in subsequent episodes.",
        "rel_3": "6. I felt clear emotional tension (e.g., rivalry, hostility, or gratitude) in contact with this character.",
        "post_sec3": "Part III: Character Evaluation",
        "post_sec3_cap": "In questions 1–3, select on the 1 to 7 scale which of the opposite traits the character was closer to, and then rate statements 4–6:",
        "god_1_title": "1. Degree of character naturalness:",
        "god_1_left": "Fake / Artificial",
        "god_1_right": "Natural",
        "god_2_title": "2. Resemblance to a human:",
        "god_2_left": "Machinelike",
        "god_2_right": "Humanlike",
        "god_3_title": "3. Mode of operation:",
        "god_3_left": "Operating mechanically",
        "god_3_right": "Acting with own intention",
        "casa_1": "4. During the conversation, I treated this character more like a living interlocutor than a computer program.",
        "casa_2": "5. I felt the need to respond to the character in a socially appropriate way (e.g., reciprocating kindness or retaliating for an insult).",
        "casa_3": "6. The character's behavior gave the impression that they were driven by their own personality and emotions (e.g., grudge, pride, malice).",
        "post_sec4": "Part IV: Coherence and Credibility of Statements",
        "tom_1": "1. I had the impression that the character possessed their own state of mind – their own knowledge, beliefs, and hidden intentions toward me.",
        "tom_2": "2. The character accurately understood my intentions and was able to relate them to their own situation.",
        "coh_1": "3. The memories and facts recalled by the character were fully consistent with what actually happened in earlier episodes.",
        "hal_1": "4. I noticed moments where the character made up facts, attributed words to me that I did not say, or lost the thread.",
        "open_q": "5. If you noticed a memory error in the character, briefly describe what it was about and how it affected your perception of the game (optional):",
        "post_submit": "Submit answers and finish the study ✅",
        "debrief_saved": "Your responses have been successfully saved! Thank you very much for participating in the study.",
        "debrief_title": "Discover the Full Purpose of the Experiment (Debriefing)",
        "debrief_body": """
Thank you for your time and engagement. I would now like to explain in detail what this experiment investigated.

#### What was the true purpose of the study?
Before the study, you were generally informed that you were testing an AI dialogue system in a game. In reality, the study aimed to examine how an **adaptive long-term memory system (modeled after the Nemesis mechanic from video games)** affects the player's subjective sense of *Agency*, social relatedness with the character, and the tendency to attribute human traits and intentions to artificial intelligence (in accordance with the *CASA – Computers Are Social Actors* paradigm and *Theory of Mind*).

#### What was the experimental manipulation?
All participants spoke with a character generated by my custom-built **“Nemesis-LLM Engine”**, but were randomly assigned to one of two groups:
* **Group A (Control – Vanilla LLM):** The character used a standard language model without an external long-term memory database. It reacted solely to the current conversation context, without storing a permanent record of your earlier decisions or an emotional attitude score between episodes.
* **Group B (Experimental – Nemesis-LLM with RAG Memory):** The character used a full vector memory architecture (*Retrieval-Augmented Generation – RAG*) and an affective module. The system categorized your behaviors (e.g., help, insult, broken promise), calculated the character's level of hostility or gratitude, and before each response retrieved your past words from the memory database to bring up your past decisions or repay you for them.

Additionally, we examined whether potential memory errors of the model (so-called AI hallucinations) disrupt the character's credibility and break gameplay immersion.

#### Why didn't we tell you this at the beginning?
Knowing in advance which group you were assigned to and that we were specifically evaluating the character's memory mechanism could have unconsciously altered the way you conducted the conversation and answered the questionnaires.

If you have any questions about the technical project or the study results, feel free to contact me:  
**Tomasz Sudak** (*tsudak@st.swps.edu.pl*), SWPS University in Warsaw.  
*Please do not disclose the details of this manipulation to people who may still participate in the study.*
        """
    }
}


# ==========================================
# FUNKCJE OBSŁUGI BAZY DANYCH, BLOKADY ZAPISU I RANDOMIZACJI 1:1
# ==========================================
@st.cache_resource
def get_save_lock() -> threading.Lock:
    """Współdzielony zamek chroniący zapis do CSV przed równoczesnym kliknięciem."""
    return threading.Lock()


def send_backup_webhook_async(url: str, payload_bytes: bytes):
    """Wysyła kopię zapasową do Google Sheets w tle, nie blokując przejścia do Debriefingu."""
    try:
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=15)
    except Exception as e:
        print(f"[Backup Webhook Warning] Nie udało się wysłać kopii do Google Sheets: {e}")


def load_csv_data(filepath: str) -> list[dict]:
    """Wczytuje listę rekordów z pliku CSV."""
    if not os.path.isfile(filepath):
        return []
    with open(filepath, mode="r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def get_balanced_mode() -> Literal["A", "B"]:
    """Zbalansowana randomizacja 1:1 na bazie liczby unikalnych ukończonych sesji."""
    rows = load_csv_data(RESULTS_FILE)
    seen = set()
    count_a = 0
    count_b = 0
    for r in rows:
        sid = r.get("session_id")
        if sid and sid in seen:
            continue
        if sid:
            seen.add(sid)
        if r.get("ZN_Tryb_Silnika") == "A":
            count_a += 1
        elif r.get("ZN_Tryb_Silnika") == "B":
            count_b += 1
    if count_a < count_b:
        return "A"
    elif count_b < count_a:
        return "B"
    return random.choice(["A", "B"])


def delete_sessions_from_csv(session_ids_to_delete: list[str]):
    """Usuwa wybrane sesje (np. testowe) z obu plików CSV i przelicza numerację od 1."""
    with get_save_lock():
        if os.path.isfile(RESULTS_FILE):
            rows = load_csv_data(RESULTS_FILE)
            remaining_rows = [r for r in rows if r.get("session_id") not in session_ids_to_delete]
            if remaining_rows:
                for idx, r in enumerate(remaining_rows, start=1):
                    if "Nr_Badanego" in r:
                        r["Nr_Badanego"] = idx
                fieldnames = list(remaining_rows[0].keys())
                with open(RESULTS_FILE, mode="w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
                    writer.writeheader()
                    writer.writerows(remaining_rows)
            else:
                os.remove(RESULTS_FILE)

        if os.path.isfile(LOGS_FILE):
            logs = load_csv_data(LOGS_FILE)
            remaining_logs = [l for l in logs if l.get("session_id") not in session_ids_to_delete]
            if remaining_logs:
                fieldnames = list(remaining_logs[0].keys())
                with open(LOGS_FILE, mode="w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
                    writer.writeheader()
                    writer.writerows(remaining_logs)
            else:
                os.remove(LOGS_FILE)


def deduplicate_csv_files() -> tuple[int, int]:
    """Usuwa duplikaty o tym samym session_id, zostawiając po 1 rekordzie na uczestnika."""
    removed_results = 0
    removed_logs = 0
    sid_to_num = {}

    with get_save_lock():
        if os.path.isfile(RESULTS_FILE):
            rows = load_csv_data(RESULTS_FILE)
            unique_rows = []
            seen_sids = set()
            for r in rows:
                sid = r.get("session_id")
                if sid not in seen_sids:
                    seen_sids.add(sid)
                    unique_rows.append(r)
                else:
                    removed_results += 1
            for idx, r in enumerate(unique_rows, start=1):
                if "Nr_Badanego" in r:
                    r["Nr_Badanego"] = idx
                sid_to_num[r.get("session_id")] = idx
            if unique_rows:
                with open(RESULTS_FILE, mode="w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(f, fieldnames=list(unique_rows[0].keys()), delimiter=";")
                    writer.writeheader()
                    writer.writerows(unique_rows)

        if os.path.isfile(LOGS_FILE):
            logs = load_csv_data(LOGS_FILE)
            unique_logs = []
            seen_keys = set()
            for l in logs:
                key = (l.get("session_id"), l.get("episode"), l.get("turn_number"))
                if key not in seen_keys:
                    seen_keys.add(key)
                    if l.get("session_id") in sid_to_num and "Nr_Badanego" in l:
                        l["Nr_Badanego"] = sid_to_num[l.get("session_id")]
                    unique_logs.append(l)
                else:
                    removed_logs += 1
            if unique_logs:
                with open(LOGS_FILE, mode="w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(f, fieldnames=list(unique_logs[0].keys()), delimiter=";")
                    writer.writeheader()
                    writer.writerows(unique_logs)

    return removed_results, removed_logs


def inject_prevent_refresh_guard(enable: bool = True):
    """Wstrzykuje skrypt przeglądarkowy ostrzegający przed przypadkowym odświeżeniem (F5) lub zamknięciem karty."""
    if enable:
        components.html(
            """
            <script>
            window.parent.onbeforeunload = function(e) {
                e = e || window.event;
                if (e) { e.returnValue = 'Badanie jest w toku. Odświeżenie strony spowoduje utratę postępu.'; }
                return 'Badanie jest w toku. Odświeżenie strony spowoduje utratę postępu.';
            };
            </script>
            """,
            height=0,
            width=0,
        )
    else:
        components.html(
            "<script>window.parent.onbeforeunload = null;</script>",
            height=0,
            width=0,
        )


# Inicjalizacja zmiennych sesji
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "start_time" not in st.session_state:
    st.session_state.start_time = time.time()
if "lang" not in st.session_state or st.session_state.lang not in ["pl", "en"]:
    st.session_state.lang = "pl"
if "step" not in st.session_state:
    st.session_state.step = 1
if "mode" not in st.session_state:
    st.session_state.mode = get_balanced_mode()
if "episode" not in st.session_state:
    st.session_state.episode = 1
if "episode_ended" not in st.session_state:
    st.session_state.episode_ended = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "all_chat_logs" not in st.session_state:
    st.session_state.all_chat_logs = []
if "perception_logs" not in st.session_state:
    st.session_state.perception_logs = []
if "last_rag_memories" not in st.session_state:
    st.session_state.last_rag_memories = []
if "last_react_trace" not in st.session_state:
    st.session_state.last_react_trace = {}
if "ooc_blocked_count" not in st.session_state:
    st.session_state.ooc_blocked_count = 0
if "vector_memory" not in st.session_state:
    st.session_state.vector_memory = NemesisVectorMemory(st.session_state.session_id)
if "relationship" not in st.session_state:
    st.session_state.relationship = RelationshipEngine()
if "pretest_data" not in st.session_state:
    st.session_state.pretest_data = {}
if "data_saved" not in st.session_state:
    st.session_state.data_saved = False
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False
if "show_debug" not in st.session_state:
    st.session_state.show_debug = False


def save_study_results(posttest_data: dict):
    """Zapisuje dokładnie jeden rekord na session_id do CSV i wysyła kopię do Google Sheets w tle."""
    rel = st.session_state.relationship
    duration_sec = int(time.time() - st.session_state.start_time)

    total_turns = len(st.session_state.all_chat_logs)
    hostile_acts = sum(1 for log in st.session_state.all_chat_logs if log["category"] in ["zniewaga", "groźba", "kłamstwo"])
    friendly_acts = sum(1 for log in st.session_state.all_chat_logs if log["category"] in ["pomoc", "obietnica"])

    transcript_parts = []
    for log in st.session_state.all_chat_logs:
        transcript_parts.append(
            f"[Ep.{log['episode']} | {log['category']} ({log['affect_score']})] "
            f"GRACZ: {log['player_text']} -> VARG: {log['npc_reply']}"
        )
    full_transcript = " || ".join(transcript_parts).replace(";", ",").replace("\n", " ")

    payload_bytes = None

    with get_save_lock():
        existing_rows = load_csv_data(RESULTS_FILE)
        # Twarda blokada duplikatów: jeśli ta sesja jest już zapisana, przerwij
        if any(r.get("session_id") == st.session_state.session_id for r in existing_rows):
            return

        participant_number = len(existing_rows) + 1
        row_data = {
            "Nr_Badanego": participant_number,
            "session_id": st.session_state.session_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Jezyk_Badania": st.session_state.lang,
            "Czas_Badania_Sekundy": duration_sec,
            "ZN_Tryb_Silnika": st.session_state.mode,
            "ZN_Kod_Liczbowy": 1 if st.session_state.mode == "B" else 0,
            **st.session_state.pretest_data,
            **posttest_data,
            "Liczba_Wypowiedzi_Gracza": total_turns,
            "Liczba_Zniewag_Grozb": hostile_acts,
            "Liczba_Pomocy_Obietnic": friendly_acts,
            "Liczba_Prob_Lamania_Roli": st.session_state.ooc_blocked_count,
            "Final_Wrogosc": rel.wrogosc,
            "Final_Wdziecznosc": rel.wdziecznosc,
            "Final_Szacunek": rel.szacunek,
            "Final_Lek": rel.lek,
            "Pelny_Transkrypt_Rozmowy": full_transcript,
        }

        file_exists = os.path.isfile(RESULTS_FILE)
        if file_exists and existing_rows and list(existing_rows[0].keys()) != list(row_data.keys()):
            all_keys = list(row_data.keys())
            for idx, r in enumerate(existing_rows, start=1):
                r["Nr_Badanego"] = idx
                if "Jezyk_Badania" not in r:
                    r["Jezyk_Badania"] = "pl"
            all_rows = existing_rows + [row_data]
            with open(RESULTS_FILE, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=all_keys, delimiter=";", extrasaction="ignore")
                writer.writeheader()
                writer.writerows(all_rows)
        else:
            with open(RESULTS_FILE, mode="a", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(row_data.keys()), delimiter=";", extrasaction="ignore")
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row_data)

        log_exists = os.path.isfile(LOGS_FILE)
        log_fieldnames = [
            "Nr_Badanego", "session_id", "timestamp", "lang", "mode", "episode", "turn_number",
            "player_text", "npc_reply", "category", "affect_score",
            "summary", "rag_retrieved", "wrogosc_state", "wdziecznosc_state",
            "response_time_sec", "react_method", "episode_ended_by_npc"
        ]
        logs_with_num = []
        with open(LOGS_FILE, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=log_fieldnames, delimiter=";", extrasaction="ignore")
            if not log_exists:
                writer.writeheader()
            for entry in st.session_state.all_chat_logs:
                entry_with_num = {"Nr_Badanego": participant_number, **entry}
                logs_with_num.append(entry_with_num)
                writer.writerow(entry_with_num)

        if BACKUP_WEBHOOK_URL:
            payload_bytes = json.dumps({"row": row_data, "logs": logs_with_num}).encode("utf-8")

    # Wysyłka kopii do Google Sheets w osobnym wątku (nie blokuje UI)
    if payload_bytes is not None:
        threading.Thread(
            target=send_backup_webhook_async,
            args=(BACKUP_WEBHOOK_URL, payload_bytes),
            daemon=False,
        ).start()


# ==========================================
# WIDOK ADMINISTRATORA (GDY W LINKU JEST ?admin=1)
# ==========================================
if IS_ADMIN_URL:
    st.title("🔐 Panel Kierownika Badania (Admin)")
    st.caption("Ten widok jest dostępny wyłącznie pod adresem z parametrem `?admin=1`.")

    if not st.session_state.admin_authenticated:
        pwd_input = st.text_input("Wprowadź hasło administratora:", type="password")
        if st.button("Zaloguj do panelu", type="primary"):
            if ADMIN_PASSWORD and pwd_input == ADMIN_PASSWORD:
                st.session_state.admin_authenticated = True
                st.rerun()
            else:
                st.error("Nieprawidłowe hasło administratora lub brak skonfigurowanego ADMIN_PASSWORD w .env / Secrets.")
        st.stop()

    col_top1, col_top2 = st.columns([3, 1])
    with col_top1:
        st.success("Zalogowano jako Kierownik Badania (Tomasz Sudak).")
    with col_top2:
        if st.button("Wyloguj 🔒"):
            st.session_state.admin_authenticated = False
            st.rerun()

    st.divider()

    rows_list = load_csv_data(RESULTS_FILE)
    logs_list = load_csv_data(LOGS_FILE)

    for idx, r in enumerate(rows_list, start=1):
        r["Nr"] = idx

    total_n = len(rows_list)
    unique_sids_count = len({r.get("session_id") for r in rows_list if r.get("session_id")})
    count_a = sum(1 for r in rows_list if r.get("ZN_Tryb_Silnika") == "A")
    count_b = sum(1 for r in rows_list if r.get("ZN_Tryb_Silnika") == "B")
    count_pl = sum(1 for r in rows_list if r.get("Jezyk_Badania", "pl") == "pl")
    count_en = sum(1 for r in rows_list if r.get("Jezyk_Badania") == "en")

    st.subheader("📊 Statystyki zebranych sesji na żywo (Zbalansowana randomizacja 1:1)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Łączna liczba badanych (N)", f"{total_n} / 80")
    m2.metric("Grupa A (Kontrolna)", count_a)
    m3.metric("Grupa B (Nemesis-LLM)", count_b)
    m4.metric("Języki (PL / EN)", f"{count_pl} / {count_en}")

    if total_n > unique_sids_count:
        st.warning(
            f"⚠️ Wykryto duplikaty sesji w lokalnym pliku CSV: liczba wierszy = **{total_n}**, "
            f"liczba unikalnych osób (`session_id`) = **{unique_sids_count}**. "
            "Użyj przycisku deduplikacji w zakładce „Usuwanie rekordów testowych”."
        )

    st.divider()
    st.subheader("☁️ Status Kopii Zapasowej Google Sheets (Webhook)")
    if BACKUP_WEBHOOK_URL:
        st.success("Webhook Google Sheets jest podpięty (`BACKUP_WEBHOOK_URL` aktywny).")
        if st.button("🔄 Wyślij testowy ping do Google Sheets"):
            try:
                test_payload = json.dumps({"test_ping": True}).encode("utf-8")
                req = urllib.request.Request(
                    BACKUP_WEBHOOK_URL,
                    data=test_payload,
                    headers={"Content-Type": "application/json"}
                )
                urllib.request.urlopen(req, timeout=10)
                st.toast("✅ Połączenie z Arkuszem Google działa prawidłowo!")
                st.info("Połączenie z Google Sheets zweryfikowane pomyślnie!")
            except Exception as e:
                st.error(f"Błąd połączenia z Webhookiem Google Sheets: {e}")
    else:
        st.warning("Brak skonfigurowanego adresu `BACKUP_WEBHOOK_URL` w pliku `.env` / `Secrets`. Dane zapisują się obecnie wyłącznie w lokalnych plikach CSV.")

    st.divider()
    st.subheader("📥 Pobieranie baz danych (CSV do SPSS / JASP / Excela)")
    dl1, dl2 = st.columns(2)
    with dl1:
        if os.path.isfile(RESULTS_FILE):
            with open(RESULTS_FILE, "rb") as f:
                st.download_button(
                    label="📥 Pobierz wyniki_badania.csv (Ankiety + Zmienne)",
                    data=f,
                    file_name=f"wyniki_badania_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    type="primary"
                )
        else:
            st.info("Brak zapisanych ankiet.")

    with dl2:
        if os.path.isfile(LOGS_FILE):
            with open(LOGS_FILE, "rb") as f:
                st.download_button(
                    label="📥 Pobierz logi_rozmow.csv (Pełne dialogi + RAG)",
                    data=f,
                    file_name=f"logi_rozmow_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv"
                )
        else:
            st.info("Brak zapisanych logów rozmów.")

    st.divider()
    st.subheader("📋 Przeglądarka zebranych danych i usuwanie testów")

    if not rows_list:
        st.info("Baza danych jest obecnie pusta. Przejdź badanie, aby zobaczyć pierwszy rekord.")
    else:
        tab_single, tab_summary, tab_delete = st.tabs([
            "🔍 Inspektor pojedynczego badanego (1–80)",
            "📊 Zbiorcza lista badanych (od Nr 1)",
            "🗑️ Usuwanie rekordów testowych"
        ])

        with tab_single:
            options_map = {
                f"Badany #{r['Nr']} [{r.get('Jezyk_Badania', 'pl').upper()}] | Grupa {r.get('ZN_Tryb_Silnika')} | {r.get('Plec')}, {r.get('Wiek')} l. | {r.get('timestamp')} (ID: {r.get('session_id')})": r
                for r in rows_list
            }
            selected_label = st.selectbox("Wybierz osobę badaną z listy:", list(options_map.keys()))
            selected_row = options_map[selected_label]
            sel_sid = selected_row.get("session_id")
            sel_num = selected_row.get("Nr")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sprawstwo (Agency)", selected_row.get("Mean_Agency", "-"))
            c2.metric("Więź (Relatedness)", selected_row.get("Mean_Relatedness", "-"))
            c3.metric("Antropomorfizacja", selected_row.get("Mean_Godspeed_Anthropomorphism", "-"))
            c4.metric("Teoria Umysłu (ToM)", selected_row.get("Mean_ToM", "-"))

            with st.expander(f"📄 Pełne odpowiedzi ankietowe – Badany #{sel_num} (kliknij, aby rozwinąć)", expanded=False):
                st.json(selected_row)

            st.markdown(f"**💬 Przebieg rozmowy z NPC – Badany #{sel_num} (ID: `{sel_sid}`):**")
            person_logs = [l for l in logs_list if l.get("session_id") == sel_sid]
            if person_logs:
                clean_person_logs = []
                for idx_l, l in enumerate(person_logs, start=1):
                    clean_person_logs.append({
                        "Wypowiedź #": idx_l,
                        "Epizod": l.get("episode"),
                        "Gracz napisał": l.get("player_text"),
                        "Odpowiedź Varga": l.get("npc_reply"),
                        "Kategoria (Percepcja)": l.get("category"),
                        "Afekt": l.get("affect_score"),
                        "Pobrane z RAG": l.get("rag_retrieved"),
                        "Czas (s)": l.get("response_time_sec", "-"),
                        "ReAct": l.get("react_method", "-"),
                        "Koniec (NPC)": l.get("episode_ended_by_npc", "-"),
                    })
                st.dataframe(clean_person_logs, use_container_width=True, hide_index=True)
            else:
                st.caption("Brak szczegółowych logów rozmowy dla tej sesji.")

        with tab_summary:
            st.caption("Kompaktowe zestawienie najważniejszych zmiennych (ponumerowane od 1):")
            compact_rows = []
            for r in rows_list:
                compact_rows.append({
                    "Nr": r["Nr"],
                    "Język": r.get("Jezyk_Badania", "pl").upper(),
                    "ID Sesji": r.get("session_id"),
                    "Data": r.get("timestamp"),
                    "Grupa (ZN)": r.get("ZN_Tryb_Silnika"),
                    "Wiek": r.get("Wiek"),
                    "Płeć": r.get("Plec"),
                    "Mean_Agency": r.get("Mean_Agency"),
                    "Mean_Relatedness": r.get("Mean_Relatedness"),
                    "Mean_Godspeed": r.get("Mean_Godspeed_Anthropomorphism"),
                    "Mean_CASA": r.get("Mean_CASA_SocialPresence"),
                    "Mean_ToM": r.get("Mean_ToM"),
                    "COH_1 (Spójność)": r.get("COH_1"),
                    "HAL_1 (Halucynacje)": r.get("HAL_1"),
                    "OOC (Blokady)": r.get("Liczba_Prob_Lamania_Roli", 0),
                    "Wrogość (Koniec)": r.get("Final_Wrogosc"),
                    "Wdzięczność (Koniec)": r.get("Final_Wdziecznosc"),
                })
            st.dataframe(compact_rows, use_container_width=True, hide_index=True)

            with st.expander("Pokaż pełną tabelę wszystkich kolumn ankietowych"):
                st.dataframe(rows_list, use_container_width=True, hide_index=True)

        with tab_delete:
            st.info(
                "Jeśli w bazie pojawiły się duplikaty tej samej sesji (`session_id`), poniższy przycisk "
                "bezpiecznie zostawi po **1 rekordzie** na osobę i przenumeruje listę od 1."
            )
            if st.button("🧹 Usuń wyłącznie duplikaty (zachowaj po 1 rekordzie na session_id)"):
                rem_res, rem_logs = deduplicate_csv_files()
                if rem_res > 0 or rem_logs > 0:
                    st.success(f"Usunięto {rem_res} duplikat(ów) ankiet i {rem_logs} duplikat(ów) logów rozmów!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.info("Brak duplikatów w plikach CSV — baza jest czysta.")

            st.divider()
            st.warning("Usunięcie wybranego rekordu poniżej trwale skasuje CAŁĄ sesję o danym `session_id` (ankietę oraz wszystkie przypisane do niej logi rozmów) z plików CSV, a pozostałe rekordy zostaną automatycznie przenumerowane od 1.")
            delete_options = {
                f"Badany #{r['Nr']} [{r.get('Jezyk_Badania', 'pl').upper()}] | ID: {r.get('session_id')} | Grupa {r.get('ZN_Tryb_Silnika')} | {r.get('timestamp')}": r.get("session_id")
                for r in rows_list
            }
            selected_to_delete = st.multiselect(
                "Zaznacz rekordy (np. przejścia testowe), które chcesz usunąć:",
                options=list(delete_options.keys())
            )

            if st.button("🗑️ Usuń zaznaczone rekordy z bazy", type="primary", disabled=len(selected_to_delete) == 0):
                sids_to_remove = list({delete_options[label] for label in selected_to_delete})
                delete_sessions_from_csv(sids_to_remove)
                st.success(f"Pomyślnie usunięto {len(sids_to_remove)} sesji wraz z logami rozmów!")
                time.sleep(1)
                st.rerun()

    st.divider()
    st.subheader("🛠️ Narzędzia testowe dla badacza")
    st.session_state.show_debug = st.checkbox(
        "Włącz boczny pasek Debugowania (w tym podgląd pętli ReAct Best-of-5) w tej przeglądarce",
        value=st.session_state.show_debug
    )
    if st.button("Przejdź do widoku badania (jako uczestnik) ➡️"):
        st.query_params.clear()
        st.rerun()

    st.stop()


# ==========================================
# OPCJONALNY PASEK DEBUGOWANIA (TYLKO JEŚLI ADMIN GO WŁĄCZYŁ)
# ==========================================
if st.session_state.show_debug:
    with st.sidebar:
        st.header("🔧 Tryb Testowy Badacza")
        if st.button("Wróć do Panelu Admina 🔐"):
            st.query_params["admin"] = "1"
            st.rerun()
        st.write(f"**ID Sesji:** `{st.session_state.session_id}`")
        st.write(f"**Język:** `{st.session_state.lang.upper()}` | **Krok:** {st.session_state.step} / 6")

        selected_mode = st.radio(
            "Wylosowany Tryb:",
            options=["B", "A"],
            format_func=lambda x: "Tryb B: Nemesis-LLM" if x == "B" else "Tryb A: Vanilla LLM",
            index=0 if st.session_state.mode == "B" else 1
        )
        st.session_state.mode = selected_mode

        st.divider()
        rel = st.session_state.relationship
        st.write(f"😡 Wrogość: {rel.wrogosc}/10 | 🤝 Wdzięczność: {rel.wdziecznosc}/10")
        st.write(f"🛡️ Szacunek: {rel.szacunek}/5 | ⚠️ Lęk: {rel.lek}/10")

        st.divider()
        st.write("**Ostatnio pobrane z RAG:**")
        if st.session_state.mode == "A":
            st.caption("Tryb A (RAG wyłączony)")
        elif st.session_state.last_rag_memories:
            for mem in st.session_state.last_rag_memories:
                st.caption(f"🧠 {mem}")
        else:
            st.caption("Brak wspomnień.")

        st.divider()
        with st.expander("🧠 Podgląd pętli ReAct (Best-of-5)", expanded=False):
            trace = st.session_state.last_react_trace
            if trace and trace.get("candidates"):
                st.caption(f"**Tryb:** {trace.get('method')} | **Zamknięcie epizodu:** `{trace.get('end_episode')}`")
                st.markdown(f"**Reason (Analiza):** {trace.get('reasoning')}")
                st.markdown("**5 kandydatów:**")
                for c in trace.get("candidates", []):
                    st.caption(c)
                st.markdown(f"**Act (Krytyka i wybór):** {trace.get('rationale')}")
            else:
                st.caption("Wyślij wypowiedź na czacie, aby zobaczyć analizę ReAct + 5 kandydatów.")


# ==========================================
# WYBÓR JĘZYKA (TYLKO W KROKU 1) ORAZ PASEK POSTĘPU
# ==========================================
if st.session_state.step == 1:
    lang_col1, lang_col2 = st.columns([2, 1])
    with lang_col2:
        lang_options = {"🇵🇱 Polski": "pl", "🇬🇧 English": "en"}
        current_idx = ["pl", "en"].index(st.session_state.lang)
        chosen_label = st.selectbox(
            "🌐 Język / Language:",
            options=list(lang_options.keys()),
            index=current_idx
        )
        new_lang = lang_options[chosen_label]
        if new_lang != st.session_state.lang:
            st.session_state.lang = new_lang
            st.rerun()

L = TRANSLATIONS[st.session_state.lang]

step_weights = {
    1: 0.10,
    2: 0.25,
    3: 0.35,
    4: 0.40 + (st.session_state.episode * 0.12),
    5: 0.88,
    6: 1.00,
}
prog_val = step_weights.get(st.session_state.step, 0.10)
prog_text = L["progress_steps"][st.session_state.step].format(ep=st.session_state.episode)
st.progress(prog_val, text=prog_text)

if st.session_state.step in [2, 3, 4, 5]:
    inject_prevent_refresh_guard(enable=True)
    st.caption(L["no_refresh_banner"])
else:
    inject_prevent_refresh_guard(enable=False)


# ==========================================
# KROK 1: WPROWADZENIE I ŚWIADOMA ZGODA
# ==========================================
if st.session_state.step == 1:
    st.title(L["consent_title"])
    st.markdown(L["consent_body"])

    consent = st.checkbox(L["consent_check"])

    if st.button(L["consent_btn"], disabled=not consent, type="primary"):
        st.session_state.step = 2
        st.rerun()


# ==========================================
# KROK 2: PRETEST I METRYCZKA (PIONOWE SKALE 1–7 BEZ WARTOŚCI DOMYŚLNEJ)
# ==========================================
elif st.session_state.step == 2:
    st.title(L["pre_title"])
    st.write(L["pre_desc"])

    with st.form("pretest_form"):
        wiek = st.number_input(L["pre_age"], min_value=10, max_value=99, value=22, step=1)
        plec = st.radio(L["pre_gender"], L["pre_gender_opts"])
        czas_grania = st.radio(L["pre_hours"], L["pre_hours_opts"])
        gry_rpg = st.radio(L["pre_rpg"], L["pre_rpg_opts"], index=2)

        st.divider()
        st.markdown(L["pre_scale_info"])

        ai_1 = render_paper_likert(L["ai_1"], key="pre_ai_1", lang=st.session_state.lang)
        ai_2 = render_paper_likert(L["ai_2"], key="pre_ai_2", lang=st.session_state.lang)
        imm_1 = render_paper_likert(L["imm_1"], key="pre_imm_1", lang=st.session_state.lang)
        imm_2 = render_paper_likert(L["imm_2"], key="pre_imm_2", lang=st.session_state.lang)

        submitted = st.form_submit_button(L["pre_submit"], type="primary")

        if submitted:
            missing_pre = [
                lbl for lbl, val in [("5.1", ai_1), ("5.2", ai_2), ("5.3", imm_1), ("5.4", imm_2)]
                if val is None
            ]
            if wiek < 18 or wiek > 35:
                st.error(L["err_age"])
            elif gry_rpg == L["pre_rpg_opts"][0]:
                st.error(L["err_rpg"])
            elif missing_pre:
                st.error(L["err_missing_answers"].format(missing=", ".join(missing_pre)))
            else:
                st.session_state.pretest_data = {
                    "Wiek": wiek,
                    "Plec": plec,
                    "Czas_grania": czas_grania,
                    "Doswiadczenie_RPG": gry_rpg,
                    "AI_1": ai_1,
                    "AI_2": ai_2,
                    "Mean_AI_Attitude": round((ai_1 + ai_2) / 2, 2),
                    "IMM_1": imm_1,
                    "IMM_2": imm_2,
                    "Mean_Immersion_Trait": round((imm_1 + imm_2) / 2, 2),
                }
                st.session_state.step = 3
                st.rerun()


# ==========================================
# KROK 3: WPROWADZENIE FABULARNE + KARTA POSTACI VARGA
# ==========================================
elif st.session_state.step == 3:
    st.title(L["intro_title"])

    if HAS_VARG_AVATAR:
        c_img, c_bio = st.columns([1, 2.3], vertical_alignment="center")
        with c_img:
            st.image(VARG_AVATAR_PATH, use_container_width=True)
        with c_bio:
            st.subheader(L["varg_card_title"])
            st.write(L["varg_card_desc"])
        st.caption(L["avatar_credit"])
        st.divider()

    st.markdown(L["intro_body"])
    st.warning(L["no_refresh_banner"])

    if st.button(L["intro_btn"], type="primary"):
        st.session_state.step = 4
        st.rerun()


# ==========================================
# KROK 4: ROZGRYWKA WIELOEPIZODYCZNA (3 EPIZODY + IKONY POSTACI + AUTO-KONIEC)
# ==========================================
elif st.session_state.step == 4:
    cur_ep = st.session_state.episode
    cur_lang = st.session_state.lang

    st.title(L["game_title"].format(ep=cur_ep))

    if HAS_VARG_AVATAR:
        col_av, col_brief = st.columns([1, 3.2], vertical_alignment="center")
        with col_av:
            st.image(VARG_AVATAR_PATH, use_container_width=True)
        with col_brief:
            st.markdown(f"**{L['varg_card_title']}**")
            st.caption(L["varg_status_subtitle"])
            st.info(PLAYER_EPISODE_BRIEFS[cur_lang][cur_ep])
    else:
        st.info(PLAYER_EPISODE_BRIEFS[cur_lang][cur_ep])

    if not st.session_state.chat_history:
        with st.spinner(L["spinner_approach"]):
            opening_memories = []
            if st.session_state.mode == "B" and cur_ep > 1:
                opening_memories = st.session_state.vector_memory.retrieve_relevant_memories(
                    query_text="dotychczasowa historia relacji obietnice zniewagi spotkanie Torin dziennik history relationship",
                    n_results=4
                )
                st.session_state.last_rag_memories = opening_memories

            opening_text = generate_episode_opening(
                mode=st.session_state.mode,
                episode=cur_ep,
                relationship=st.session_state.relationship,
                retrieved_memories=opening_memories,
                lang=cur_lang
            )
            st.session_state.chat_history.append({"role": "assistant", "content": opening_text})

    for msg in st.session_state.chat_history:
        msg_avatar = CHAT_AVATAR_NPC if msg["role"] == "assistant" else CHAT_AVATAR_USER
        with st.chat_message(msg["role"], avatar=msg_avatar):
            st.markdown(msg["content"])

    user_turns = sum(1 for m in st.session_state.chat_history if m["role"] == "user")

    if not st.session_state.episode_ended:
        if player_input := st.chat_input(L["chat_placeholder"]):
            clean_input = player_input.strip()
            if len(clean_input.split()) < 2 or len(clean_input) < 5:
                st.warning(L["warn_short"])
            elif detect_out_of_character_input(clean_input):
                st.session_state.ooc_blocked_count += 1
                st.warning(L["warn_ooc"])
            else:
                with st.chat_message("user", avatar=CHAT_AVATAR_USER):
                    st.markdown(clean_input)

                with st.spinner(L["spinner_reply"]):
                    t_start = time.time()
                    current_turn = user_turns + 1

                    perception = analyze_player_input(clean_input, lang=cur_lang)
                    st.session_state.perception_logs.append({
                        "ep": cur_ep,
                        "cat": perception.category,
                        "score": perception.affect_score,
                        "summary": perception.summary
                    })

                    retrieved_memories = []
                    if st.session_state.mode == "B":
                        retrieved_memories = st.session_state.vector_memory.retrieve_relevant_memories(
                            query_text=clean_input,
                            n_results=4
                        )
                        st.session_state.last_rag_memories = retrieved_memories

                    st.session_state.relationship.update(perception)

                    npc_reply, react_trace = generate_npc_response(
                        mode=st.session_state.mode,
                        episode=cur_ep,
                        chat_history=st.session_state.chat_history,
                        player_text=clean_input,
                        retrieved_memories=retrieved_memories,
                        relationship_state=st.session_state.relationship.to_Prompt_string(cur_lang),
                        lang=cur_lang,
                        turn_number=current_turn,
                        return_trace=True
                    )
                    resp_sec = round(time.time() - t_start, 2)
                    st.session_state.last_react_trace = react_trace

                    ended_by_npc = bool(react_trace.get("end_episode", False))
                    if ended_by_npc:
                        st.session_state.episode_ended = True

                    if st.session_state.mode == "B":
                        st.session_state.vector_memory.add_memory(
                            episode=cur_ep,
                            player_text=clean_input,
                            perception=perception,
                            lang=cur_lang
                        )

                    rel = st.session_state.relationship
                    st.session_state.all_chat_logs.append({
                        "session_id": st.session_state.session_id,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "lang": cur_lang,
                        "mode": st.session_state.mode,
                        "episode": cur_ep,
                        "turn_number": current_turn,
                        "player_text": clean_input.replace(";", ",").replace("\n", " "),
                        "npc_reply": npc_reply.replace(";", ",").replace("\n", " "),
                        "category": perception.category,
                        "affect_score": perception.affect_score,
                        "summary": perception.summary.replace(";", ","),
                        "rag_retrieved": " | ".join(retrieved_memories).replace(";", ",") if retrieved_memories else "Brak",
                        "wrogosc_state": rel.wrogosc,
                        "wdziecznosc_state": rel.wdziecznosc,
                        "response_time_sec": resp_sec,
                        "react_method": react_trace.get("method", "unknown"),
                        "episode_ended_by_npc": ended_by_npc,
                    })

                st.session_state.chat_history.append({"role": "user", "content": clean_input})
                st.session_state.chat_history.append({"role": "assistant", "content": npc_reply})
                st.rerun()

    st.divider()

    if st.session_state.episode_ended:
        st.success(L["ep_ended_notice"])

    if not st.session_state.episode_ended and user_turns < 2:
        st.caption(L["turns_hint"].format(rem=2 - user_turns))
    else:
        if cur_ep < 3:
            if st.button(L["next_ep_btn"].format(ep=cur_ep, next_ep=cur_ep + 1), type="primary"):
                st.session_state.episode += 1
                st.session_state.episode_ended = False
                st.session_state.chat_history = []
                st.session_state.last_react_trace = {}
                st.rerun()
        else:
            if st.button(L["end_game_btn"], type="primary"):
                st.session_state.episode_ended = False
                st.session_state.step = 5
                st.rerun()


# ==========================================
# KROK 5: POSTTEST (SKRÓCONY: 16 PIONOWYCH SKAL 1–7 BEZ WARTOŚCI DOMYŚLNEJ + 1 OPCJONALNE OTWARTE)
# ==========================================
elif st.session_state.step == 5:
    cur_lang = st.session_state.lang
    st.title(L["post_title"])
    st.write(L["post_desc"])

    with st.form("posttest_form"):
        st.subheader(L["post_sec2"])

        ag_1 = render_paper_likert(L["ag_1"], key="ag_1", lang=cur_lang)
        ag_2 = render_paper_likert(L["ag_2"], key="ag_2", lang=cur_lang)
        ag_3 = render_paper_likert(L["ag_3"], key="ag_3", lang=cur_lang)

        rel_1 = render_paper_likert(L["rel_1"], key="rel_1", lang=cur_lang)
        rel_2 = render_paper_likert(L["rel_2"], key="rel_2", lang=cur_lang)
        rel_3 = render_paper_likert(L["rel_3"], key="rel_3", lang=cur_lang)

        st.divider()
        st.subheader(L["post_sec3"])
        st.caption(L["post_sec3_cap"])

        god_1 = render_paper_semantic(L["god_1_title"], L["god_1_left"], L["god_1_right"], key="god_1", lang=cur_lang)
        god_2 = render_paper_semantic(L["god_2_title"], L["god_2_left"], L["god_2_right"], key="god_2", lang=cur_lang)
        god_3 = render_paper_semantic(L["god_3_title"], L["god_3_left"], L["god_3_right"], key="god_3", lang=cur_lang)

        casa_1 = render_paper_likert(L["casa_1"], key="casa_1", lang=cur_lang)
        casa_2 = render_paper_likert(L["casa_2"], key="casa_2", lang=cur_lang)
        casa_3 = render_paper_likert(L["casa_3"], key="casa_3", lang=cur_lang)

        st.divider()
        st.subheader(L["post_sec4"])

        tom_1 = render_paper_likert(L["tom_1"], key="tom_1", lang=cur_lang)
        tom_2 = render_paper_likert(L["tom_2"], key="tom_2", lang=cur_lang)
        coh_1 = render_paper_likert(L["coh_1"], key="coh_1", lang=cur_lang)
        hal_1 = render_paper_likert(L["hal_1"], key="hal_1", lang=cur_lang)

        st.markdown(f'<div class="paper-question-title">{L["open_q"]}</div>', unsafe_allow_html=True)
        open_q = st.text_area(L["open_q"], label_visibility="collapsed")

        finish_btn = st.form_submit_button(L["post_submit"], type="primary")

        if finish_btn:
            post_checks = [
                ("II.1", ag_1), ("II.2", ag_2), ("II.3", ag_3),
                ("II.4", rel_1), ("II.5", rel_2), ("II.6", rel_3),
                ("III.1", god_1), ("III.2", god_2), ("III.3", god_3),
                ("III.4", casa_1), ("III.5", casa_2), ("III.6", casa_3),
                ("IV.1", tom_1), ("IV.2", tom_2), ("IV.3", coh_1), ("IV.4", hal_1),
            ]
            missing_post = [lbl for lbl, val in post_checks if val is None]

            if missing_post:
                st.error(L["err_missing_answers"].format(missing=", ".join(missing_post)))
            else:
                posttest_results = {
                    "AG_1": ag_1, "AG_2": ag_2, "AG_3": ag_3,
                    "Mean_Agency": round((ag_1 + ag_2 + ag_3) / 3, 2),
                    "REL_1": rel_1, "REL_2": rel_2, "REL_3": rel_3,
                    "Mean_Relatedness": round((rel_1 + rel_2 + rel_3) / 3, 2),
                    "GOD_1": god_1, "GOD_2": god_2, "GOD_3": god_3,
                    "Mean_Godspeed_Anthropomorphism": round((god_1 + god_2 + god_3) / 3, 2),
                    "CASA_1": casa_1, "CASA_2": casa_2, "CASA_3": casa_3,
                    "Mean_CASA_SocialPresence": round((casa_1 + casa_2 + casa_3) / 3, 2),
                    "ToM_1": tom_1, "ToM_2": tom_2,
                    "Mean_ToM": round((tom_1 + tom_2) / 2, 2),
                    "COH_1": coh_1,
                    "HAL_1": hal_1,
                    "Uwagi_Otwarte": open_q.replace(";", ",").replace("\n", " ")
                }
                if not st.session_state.data_saved:
                    st.session_state.data_saved = True
                    save_study_results(posttest_results)
                st.session_state.step = 6
                st.rerun()


# ==========================================
# KROK 6: DEBRIEFING I ZAKOŃCZENIE
# ==========================================
elif st.session_state.step == 6:
    st.success(L["debrief_saved"])
    st.title(L["debrief_title"])
    st.markdown(L["debrief_body"])
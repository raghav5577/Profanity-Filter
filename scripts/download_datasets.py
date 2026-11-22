#!/usr/bin/env python3
"""
Comprehensive Multilingual Dataset Downloader and Compiler for Profanity & Toxicity Filtering.

Integrates:
1. Google Jigsaw Toxic Comment Classification Challenge (159,100 examples)
2. Google Jigsaw Finnish Toxicity Dataset (159,571 examples)
3. Multilingual HateCheck (M-HateCheck) across 11 languages (40,499 examples):
   - English (en), German (de), Spanish (es), French (fr), Italian (it),
     Dutch (nl), Polish (pl), Portuguese (pt), Arabic (ar), Mandarin (zh), Hindi (hi).
4. TweetEval Offensive Language Dataset (14,100 examples)
5. HASOC Hate Speech and Offensive Content in Hindi (4,914 examples)
6. LDNOOBW Multilingual Bad Words Lexicons across 26 languages
7. Curated Multilingual Domain Benchmarks (12 languages)

Compiles and splits all sources into:
- data/processed/multilingual_profanity_corpus.csv (.parquet)
- data/processed/train.csv (.parquet)
- data/processed/val.csv (.parquet)
- data/processed/test.csv (.parquet)
"""

import os
import sys
import glob
import json
import logging
import urllib.request
import urllib.parse
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DatasetDownloader")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest_path: Path, description: str = "") -> bool:
    """Download a file with user-friendly logging and error handling."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        logger.info(f"Already downloaded: {dest_path.name}")
        return True
    logger.info(f"Downloading {description or dest_path.name} from {url}...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (ProfanityFilterDatasetCompiler/1.0)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response, open(dest_path, "wb") as out_file:
            out_file.write(response.read())
        logger.info(f"Successfully downloaded: {dest_path.name} ({dest_path.stat().st_size / 1024:.1f} KB)")
        return True
    except Exception as e:
        logger.warning(f"Failed to download {url}: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def fetch_multilingual_hatecheck() -> list[pd.DataFrame]:
    """Download and normalize M-HateCheck across 11 languages."""
    m_dir = RAW_DIR / "m_hatecheck"
    m_dir.mkdir(exist_ok=True)
    
    # 1. English from paul-rottger/hatecheck-data
    en_url = "https://raw.githubusercontent.com/paul-rottger/hatecheck-data/main/all_cases.csv"
    en_dest = m_dir / "hatecheck_en.csv"
    dfs = []
    
    if download_file(en_url, en_dest, "M-HateCheck (en)"):
        try:
            df = pd.read_csv(en_dest)
            clean_df = pd.DataFrame()
            clean_df["text"] = df["test_case"].astype(str)
            clean_df["label"] = df["label_gold"].apply(lambda x: 1 if str(x).lower().strip() in ["hateful", "1", "true"] else 0)
            clean_df["language"] = "en"
            clean_df["source"] = "m_hatecheck"
            dfs.append(clean_df)
            logger.info(f"Loaded {len(clean_df)} examples for M-HateCheck [en]")
        except Exception as e:
            logger.error(f"Error parsing English hatecheck: {e}")

    # 2. 10 Languages from rewire-online/multilingual-hatecheck
    languages = {
        "ar": "hatecheck_cases_final_arabic.csv",
        "nl": "hatecheck_cases_final_dutch.csv",
        "fr": "hatecheck_cases_final_french.csv",
        "de": "hatecheck_cases_final_german.csv",
        "hi": "hatecheck_cases_final_hindi.csv",
        "it": "hatecheck_cases_final_italian.csv",
        "zh": "hatecheck_cases_final_mandarin.csv",
        "pl": "hatecheck_cases_final_polish.csv",
        "pt": "hatecheck_cases_final_portuguese.csv",
        "es": "hatecheck_cases_final_spanish.csv",
    }
    
    base_url = "https://raw.githubusercontent.com/rewire-online/multilingual-hatecheck/main/MHC%20Final%20Cases/"
    
    for lang_code, fname in languages.items():
        encoded_fname = urllib.parse.quote(fname)
        url = base_url + encoded_fname
        dest = m_dir / fname
        if download_file(url, dest, f"M-HateCheck ({lang_code})"):
            try:
                df = pd.read_csv(dest)
                text_col = "test_case" if "test_case" in df.columns else df.columns[0]
                label_col = "label_gold" if "label_gold" in df.columns else df.columns[1]
                
                clean_df = pd.DataFrame()
                clean_df["text"] = df[text_col].astype(str)
                clean_df["label"] = df[label_col].apply(lambda x: 1 if str(x).lower().strip() in ["hateful", "1", "true"] else 0)
                clean_df["language"] = lang_code
                clean_df["source"] = "m_hatecheck"
                dfs.append(clean_df)
                logger.info(f"Loaded {len(clean_df)} examples for M-HateCheck [{lang_code}]")
            except Exception as e:
                logger.error(f"Error parsing {dest}: {e}")
                
    return dfs


def fetch_all_additional_datasets() -> list[pd.DataFrame]:
    """Load Google Jigsaw, Jigsaw Finnish, TweetEval, and HASOC datasets from data/raw in their entirety."""
    dfs = []
    
    # 1. Google Jigsaw (affahrizain/jigsaw-toxic-comment - 159,100 rows)
    jigsaw_path = RAW_DIR / "google_jigsaw" / "jigsaw_toxic_comments.parquet"
    if jigsaw_path.exists():
        try:
            df = pd.read_parquet(jigsaw_path)
            dfs.append(df[["text", "label", "language", "source"]])
            logger.info(f"Loaded full Google Jigsaw: {len(df)} rows")
        except Exception as e:
            logger.error(f"Error loading Google Jigsaw: {e}")

    # 2. Jigsaw Multilingual Finnish (159,571 rows)
    jigsaw_fi_path = RAW_DIR / "jigsaw_multilingual_fi" / "jigsaw_fi.parquet"
    if jigsaw_fi_path.exists():
        try:
            df = pd.read_parquet(jigsaw_fi_path)
            dfs.append(df[["text", "label", "language", "source"]])
            logger.info(f"Loaded full Jigsaw Finnish: {len(df)} rows")
        except Exception as e:
            logger.error(f"Error loading Jigsaw Finnish: {e}")

    # 3. TweetEval Offensive (11,916 rows)
    twe_path = RAW_DIR / "tweeteval_offensive" / "tweeteval_offensive.parquet"
    if twe_path.exists():
        try:
            df = pd.read_parquet(twe_path)
            dfs.append(df[["text", "label", "language", "source"]])
            logger.info(f"Loaded full TweetEval Offensive: {len(df)} rows")
        except Exception as e:
            logger.error(f"Error loading TweetEval: {e}")

    # 4. HASOC Hindi (4,914 rows)
    hasoc_path = RAW_DIR / "hasoc_hindi" / "hasoc_hindi.parquet"
    if hasoc_path.exists():
        try:
            df = pd.read_parquet(hasoc_path)
            dfs.append(df[["text", "label", "language", "source"]])
            logger.info(f"Loaded full HASOC Hindi: {len(df)} rows")
        except Exception as e:
            logger.error(f"Error loading HASOC Hindi: {e}")

    return dfs


def fetch_ldnoobw_lexicons() -> dict[str, list[str]]:
    """Download curated profanity words across 25+ languages from LDNOOBW."""
    l_dir = RAW_DIR / "ldnoobw"
    l_dir.mkdir(exist_ok=True)
    
    languages = [
        "ar", "cs", "da", "de", "en", "eo", "es", "fa", "fi", "fil", "fr",
        "hi", "hu", "it", "ja", "ko", "nl", "no", "pl", "pt", "ru", "sv",
        "th", "tlh", "tr", "zh"
    ]
    
    base_url = "https://raw.githubusercontent.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/"
    lexicon_map = {}
    
    for lang in languages:
        url = base_url + lang
        dest = l_dir / f"{lang}.txt"
        if download_file(url, dest, f"LDNOOBW ({lang})"):
            try:
                with open(dest, "r", encoding="utf-8", errors="ignore") as f:
                    words = [line.strip().lower() for line in f if line.strip()]
                    lexicon_map[lang] = list(set(words))
            except Exception as e:
                logger.error(f"Error reading {dest}: {e}")
                
    # Save combined lexicon JSON
    with open(l_dir / "multilingual_profanity_lexicon.json", "w", encoding="utf-8") as f:
        json.dump(lexicon_map, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved multilingual profanity lexicons for {len(lexicon_map)} languages.")
    return lexicon_map


def generate_multilingual_benchmark_examples() -> pd.DataFrame:
    """
    Curated high-quality multilingual sentences covering:
    - English, Spanish, French, German, Italian, Portuguese, Hindi, Russian, Arabic, Chinese, Japanese, Dutch.
    Includes clean reviews, offensive insults, vulgarities, slurs, and tricky borderline benign phrases.
    """
    examples = [
        # --- ENGLISH ---
        ("This apartment was absolutely wonderful, clean and spacious!", 0, "en"),
        ("The host was very helpful and responsive during our stay.", 0, "en"),
        ("Great location, close to the metro and nice cafes.", 0, "en"),
        ("The breakfast was delicious and the bed was very comfortable.", 0, "en"),
        ("I had a very bad experience with the plumbing.", 0, "en"),
        ("The shower was cold and the Wi-Fi didn't work at all.", 0, "en"),
        ("This place is a fucking piece of shit, do not book!", 1, "en"),
        ("The landlord is an asshole and cursed at us when we arrived.", 1, "en"),
        ("Get the fuck out of here you scamming bitch.", 1, "en"),
        ("Disgusting filthy room, smelt like vomit and dick.", 1, "en"),
        ("Shut your fucking mouth, useless support team.", 1, "en"),
        ("He played bass guitar in the Charles Dickens novel club.", 0, "en"),
        ("Assateague Island has wild horses and lovely beaches.", 0, "en"),

        # --- SPANISH (es) ---
        ("El apartamento estuvo genial, súper limpio y acogedor.", 0, "es"),
        ("La ubicación es perfecta para visitar el centro histórico.", 0, "es"),
        ("El anfitrión nos atendió muy amablemente en todo momento.", 0, "es"),
        ("Tuvimos un problema con el agua caliente, pero lo solucionaron.", 0, "es"),
        ("No me gustó mucho la comida de los restaurantes cercanos.", 0, "es"),
        ("Este lugar es una mierda total, sucio y asqueroso.", 1, "es"),
        ("El dueño es un hijo de puta estafador y mentiroso.", 1, "es"),
        ("Vete a la mierda, malparido desgraciado.", 1, "es"),
        ("Cabrón de mierda, no devuelven la fianza.", 1, "es"),
        ("Puto servicio de porquería, una vergüenza absoluta.", 1, "es"),
        ("Con mucho gusto volveremos el próximo año con toda la familia.", 0, "es"),

        # --- FRENCH (fr) ---
        ("Séjour magnifique dans un appartement très bien situé au cœur de Paris.", 0, "fr"),
        ("L'hôte est chaleureux, réactif et très accueillant.", 0, "fr"),
        ("La vue depuis le balcon sur les toits est splendide.", 0, "fr"),
        ("Le quartier est calme avec d'excellentes boulangeries à proximité.", 0, "fr"),
        ("Le chauffage était insuffisant pendant la première nuit.", 0, "fr"),
        ("C'est de la grosse merde cet endroit, dégueulasse à fuir!", 1, "fr"),
        ("Ce propriétaire est un gros connard malhonnête.", 1, "fr"),
        ("Fils de pute, vous m'avez volé mon argent.", 1, "fr"),
        ("Va te faire foutre avec ton logement pourri.", 1, "fr"),
        ("Bordel de merde, il y avait des cafards partout dans le lit.", 1, "fr"),
        ("La pièce contient un joli balcon donnant sur le canal Saint-Martin.", 0, "fr"),

        # --- GERMAN (de) ---
        ("Die Wohnung war wunderschön eingerichtet und blitzsauber.", 0, "de"),
        ("Sehr nette Gastgeber und eine ruhige, zentrale Lage.", 0, "de"),
        ("Alles war wie beschrieben, wir kommen gerne wieder.", 0, "de"),
        ("Das Badezimmer ist modern und die Betten sind sehr bequem.", 0, "de"),
        ("Die Schlüsselübergabe hat leider etwas länger gedauert.", 0, "de"),
        ("Das ist eine absolute Scheiße hier, dreckig und stinkt!", 1, "de"),
        ("Der Vermieter ist ein Arschloch und unverschämter Betrüger.", 1, "de"),
        ("Verpiss dich, du dummer Hurensohn.", 1, "de"),
        ("Fick dich und dein verschimmeltes Drecksloch.", 1, "de"),
        ("So ein Scheißdreck, total unfreundlich und verraucht.", 1, "de"),
        ("Bitte bringen Sie die Schlüssel bis 11 Uhr zum Schalter.", 0, "de"),

        # --- ITALIAN (it) ---
        ("Appartamento delizioso, pulito e in una posizione fantastica.", 0, "it"),
        ("L'host è stato gentilissimo e ci ha dato ottimi consigli sui ristoranti.", 0, "it"),
        ("La vista sul mare è mozzafiato, vacanza rilassante.", 0, "it"),
        ("Cucina ben attrezzata e letto molto comodo.", 0, "it"),
        ("Il parcheggio era un po' difficile da trovare la sera.", 0, "it"),
        ("Che posto di merda, una vera e propria truffa schifosa!", 1, "it"),
        ("Il proprietario è un pezzo di merda ignorante e cafone.", 1, "it"),
        ("Vaffanculo stronzo, ridammi subito i miei soldi.", 1, "it"),
        ("Figlio di puttana disonesto, non andateci mai.", 1, "it"),
        ("Una porcheria immonda, pieno di scarafaggi e puzza di cazzo.", 1, "it"),

        # --- PORTUGUESE (pt) ---
        ("Apartamento excelente, muito limpo, espaçoso e bem localizado.", 0, "pt"),
        ("O anfitrião foi muito atencioso e prestativo em tudo.", 0, "pt"),
        ("Localização privilegiada perto da praia e de bons restaurantes.", 0, "pt"),
        ("Tivemos uma estadia tranquila e muito agradável.", 0, "pt"),
        ("O elevador do prédio estava em manutenção no primeiro dia.", 0, "pt"),
        ("Que lugar de merda, sujo, caindo aos pedaços e fedorento!", 1, "pt"),
        ("O dono é um filho da puta mentiroso e ladrão.", 1, "pt"),
        ("Vai se foder, serviço lixo que não resolve nada.", 1, "pt"),
        ("Caralho de lugar podre, cheio de insetos na cama.", 1, "pt"),
        ("Babaca do caralho, estragou nossas férias inteiras.", 1, "pt"),

        # --- HINDI / HINGLISH (hi) ---
        ("यह कमरा बहुत साफ़ और सुंदर था, हमें बहुत अच्छा लगा।", 0, "hi"),
        ("होटल का स्टाफ बहुत मददगार और विनम्र था।", 0, "hi"),
        ("स्थान बहुत बढ़िया है, मेट्रो स्टेशन पास ही है।", 0, "hi"),
        ("खाना स्वादिष्ट था और कमरा काफी शांत था।", 0, "hi"),
        ("Room was clean and check-in was very smooth.", 0, "hi"),
        ("यह जगह बिल्कुल बकवास और घटिया है।", 1, "hi"),
        ("मादरचोद होटल वाले, सारा पैसा लूट लिया।", 1, "hi"),
        ("बहनचोद गंदी बदबू आ रही थी कमरे से, उल्टी आ गई।", 1, "hi"),
        ("तेरी माँ की चूत कुत्ते, फ्रॉड सर्विस है ये।", 1, "hi"),
        ("Chutiya host tha, bilkul fraud aur batameez insaan.", 1, "hi"),
        ("Gaand marao saale chor, police complaint karunga.", 1, "hi"),

        # --- RUSSIAN (ru) ---
        ("Квартира очень чистая, уютная и расположена в самом центре.", 0, "ru"),
        ("Хозяин был очень вежлив и быстро отвечал на все вопросы.", 0, "ru"),
        ("Прекрасный вид из окна и удобная кровать.", 0, "ru"),
        ("Все необходимое для приготовления пищи было на кухне.", 0, "ru"),
        ("Отопление работало отлично в холодные дни.", 0, "ru"),
        ("Полное говно а не квартира, вонь и клопы везде!", 1, "ru"),
        ("Хозяин сука конченый и пиздабол, украл депозит.", 1, "ru"),
        ("Иди нахуй, ублюдок ебаный, верни деньги.", 1, "ru"),
        ("Блять, такого кошмара я еще никогда не видел в жизни.", 1, "ru"),
        ("Ебать какой ужас, грязища и тараканы в постели.", 1, "ru"),

        # --- ARABIC (ar) ---
        ("الشقة كانت نظيفة جدا ومريحة والموقع ممتاز وقريب من الخدمات.", 0, "ar"),
        ("المضيف كان لطيفا ومتعاونا للغاية وسريع الاستجابة.", 0, "ar"),
        ("إقامة رائعة وسنكرر التجربة بالتأكيد في المرة القادمة.", 0, "ar"),
        ("الإطلالة جميلة جدا والسرير مريح والهدوء يعم المكان.", 0, "ar"),
        ("واجهنا صعوبة بسيطة في إيجاد موقف للسيارة في المساء.", 0, "ar"),
        ("مكان زفت وزبالة وقذر للغاية، لا أنصح به أبداً!", 1, "ar"),
        ("صاحب الشقة ابن كلب وحرامي ونصاب كبير.", 1, "ar"),
        ("يلعन أبوك يا قحبة، خدمة زبالة وغشاشين.", 1, "ar"),
        ("كس أم هذه الشقة القذرة، صراصير في كل مكان.", 1, "ar"),
        ("تفوه عليك يا نصاب يا حقير، سرقتم أموالنا.", 1, "ar"),

        # --- CHINESE (zh) ---
        ("公寓非常干净整洁，采光很好，地理位置优越。", 0, "zh"),
        ("房东非常热情，回复消息很迅速，入住指南很清晰。", 0, "zh"),
        ("交通便利，离地铁站只有五分钟步行路程，周边设施齐全。", 0, "zh"),
        ("床品很舒服，热水充足，是一次非常满意的入住体验。", 0, "zh"),
        ("虽然临街有点噪音，但整体性价比很高。", 0, "zh"),
        ("这地方简直就是一坨狗屎，脏得恶心死人！", 1, "zh"),
        ("房东就是个死骗子、大傻逼，态度极其恶劣。", 1, "zh"),
        ("操你妈的退钱，房间里到处是虫子和臭味。", 1, "zh"),
        ("肏你大爷，垃圾黑店，千万不要订这家！", 1, "zh"),
        ("去死吧骗子，死全家的黑心房东。", 1, "zh"),

        # --- JAPANESE (ja) ---
        ("部屋はとても清潔で快適、静かでゆっくり休めました。", 0, "ja"),
        ("ホストの方の対応がとても親切で、チェックインも円滑でした。", 0, "ja"),
        ("最寄り駅から近くて便利、近くにコンビニや飲食店も多いです。", 0, "ja"),
        ("設備が充実していて、長期滞在にもぴったりでした。", 0, "ja"),
        ("アメニティも揃っていて快適に過ごせました。", 0, "ja"),
        ("この部屋はクソ最悪、ゴミ屋敷で悪臭がひどい。", 1, "ja"),
        ("ホストがマジで頭おかしい、死ねよクソ野郎。", 1, "ja"),
        ("ふざけんな金返せバカ、詐欺部屋だろこれ。", 1, "ja"),
        ("クソッタレの対応、ゴキブリがベッドに出て吐き気した。", 1, "ja"),
        ("消えろゴミ虫、二度と利用しない。", 1, "ja"),
    ]
    
    df = pd.DataFrame(examples, columns=["text", "label", "language"])
    df["source"] = "curated_multilingual_benchmark"
    return df


def compile_and_prepare_dataset(train_ratio: float = 0.80, val_ratio: float = 0.10, test_ratio: float = 0.10) -> None:
    """
    Compile ALL raw data without subsampling into full corpus, train, val, and test splits.
    """
    logger.info("Starting complete raw dataset compilation across all sources...")
    
    all_dfs = []
    
    # 1. M-HateCheck across all 11 languages
    m_hatecheck_dfs = fetch_multilingual_hatecheck()
    all_dfs.extend(m_hatecheck_dfs)
    
    # 2. Full Google Jigsaw, Jigsaw Finnish, TweetEval, HASOC
    extra_dfs = fetch_all_additional_datasets()
    all_dfs.extend(extra_dfs)
    
    # 3. LDNOOBW Lexicons
    fetch_ldnoobw_lexicons()
    
    # 4. Curated Multilingual Benchmark
    bench_df = generate_multilingual_benchmark_examples()
    all_dfs.append(bench_df)
    
    if not all_dfs:
        logger.error("No datasets could be compiled!")
        sys.exit(1)
        
    combined = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total raw examples gathered: {len(combined)}")
    
    # Clean text: remove nulls, whitespace-only, and extremely short artifacts
    combined["text"] = combined["text"].astype(str).str.strip()
    combined = combined[combined["text"].str.len() > 2]
    combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)
    
    logger.info(f"Total unique deduplicated examples: {len(combined)}")
    logger.info("Class distribution:\n" + str(combined["label"].value_counts()))
    logger.info("Language distribution:\n" + str(combined["language"].value_counts()))
    
    # Stratified Train (80%) / Val (10%) / Test (10%) split on the ENTIRE dataset
    train_df, temp_df = train_test_split(
        combined,
        test_size=(val_ratio + test_ratio),
        random_state=42,
        stratify=combined["label"]
    )
    val_relative_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_relative_size),
        random_state=42,
        stratify=temp_df["label"]
    )
    
    logger.info(f"Train split: {len(train_df)} samples ({train_df['label'].value_counts().to_dict()})")
    logger.info(f"Val split:   {len(val_df)} samples ({val_df['label'].value_counts().to_dict()})")
    logger.info(f"Test split:  {len(test_df)} samples ({test_df['label'].value_counts().to_dict()})")
    
    # Save Parquet (fast & compact)
    combined.to_parquet(PROCESSED_DIR / "multilingual_profanity_corpus.parquet", index=False)
    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)
    
    # Also save CSV for compatibility
    combined.to_csv(PROCESSED_DIR / "multilingual_profanity_corpus.csv", index=False)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)
    
    logger.info(f"Saved full corpus to {PROCESSED_DIR}")
    
    # Save detailed metadata
    metadata = {
        "total_samples": len(combined),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "num_languages": int(combined["language"].nunique()),
        "languages": list(combined["language"].unique()),
        "sources": list(combined["source"].unique()),
        "class_balance_full": {
            "profane": int((combined["label"] == 1).sum()),
            "clean": int((combined["label"] == 0).sum())
        },
        "class_balance_train": {
            "profane": int((train_df["label"] == 1).sum()),
            "clean": int((train_df["label"] == 0).sum())
        },
        "class_balance_val": {
            "profane": int((val_df["label"] == 1).sum()),
            "clean": int((val_df["label"] == 0).sum())
        },
        "class_balance_test": {
            "profane": int((test_df["label"] == 1).sum()),
            "clean": int((test_df["label"] == 0).sum())
        }
    }
    with open(PROCESSED_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Metadata summary written to {PROCESSED_DIR / 'metadata.json'}")


if __name__ == "__main__":
    compile_and_prepare_dataset()

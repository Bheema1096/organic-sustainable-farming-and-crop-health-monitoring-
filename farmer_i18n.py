"""
GreenAI Multilingual Farmer Localization Engine
=============================================
Translates farmer recommendations, dashboard KPIs, soil/irrigation status,
and voice-over scripts into the farmer's chosen language:
English, Telugu, Hindi, Tamil, Kannada, and Marathi.
"""

from typing import Any, Dict, List
import streamlit as st

import farmer_remedies_i18n

try:
    from deep_translator import GoogleTranslator
    HAS_TRANSLATOR = True
except Exception:
    HAS_TRANSLATOR = False


LANGUAGE_OPTIONS: Dict[str, Dict[str, str]] = {
    "English": {
        "code": "en",
        "bcp47": "en-IN",
        "gtts_lang": "en",
        "gtts_tld": "co.in",
        "native_label": "English",
    },
    "తెలుగు (Telugu)": {
        "code": "te",
        "bcp47": "te-IN",
        "gtts_lang": "te",
        "gtts_tld": "com",
        "native_label": "తెలుగు",
    },
    "हिन्दी (Hindi)": {
        "code": "hi",
        "bcp47": "hi-IN",
        "gtts_lang": "hi",
        "gtts_tld": "co.in",
        "native_label": "हिन्दी",
    },
    "தமிழ் (Tamil)": {
        "code": "ta",
        "bcp47": "ta-IN",
        "gtts_lang": "ta",
        "gtts_tld": "com",
        "native_label": "தமிழ்",
    },
    "ಕನ್ನಡ (Kannada)": {
        "code": "kn",
        "bcp47": "kn-IN",
        "gtts_lang": "kn",
        "gtts_tld": "com",
        "native_label": "ಕನ್ನಡ",
    },
    "मराठी (Marathi)": {
        "code": "mr",
        "bcp47": "mr-IN",
        "gtts_lang": "mr",
        "gtts_tld": "com",
        "native_label": "मराठी",
    },
}

LANGUAGE_NAMES: List[str] = list(LANGUAGE_OPTIONS.keys())


UI_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en": {
        "lang_label": "🌐 Farmer Language",
        "dashboard_title": "🌿 7. Farmer Dashboard (Web / Mobile Application)",
        "crop_health": "Crop Health",
        "soil_health": "Soil Health",
        "irrigation": "Irrigation",
        "predicted_yield": "Predicted Yield",
        "tonnes": "Tonnes",
        "t_per_ha": "T/ha",
        "healthy": "Healthy",
        "disease_prefix": "Disease",
        "soil_good": "Good",
        "soil_low_n": "Low N (Deficient)",
        "soil_acidic": "Acidic Stress",
        "soil_moderate": "Moderate",
        "irrig_immediate": "Required Immediately",
        "irrig_6hrs": "Required in 6 hrs",
        "irrig_optimal": "Optimal (No Water)",
        "crop_img_analysis": "Crop Image Analysis",
        "status_healthy": "Status: Healthy",
        "disease_detected": "Disease Detected",
        "crop_label": "Crop",
        "confidence_label": "Confidence",
        "ai_recommendations": "🤖 AI Recommendations",
        "organic_compost": "🌱 Organic Compost",
        "bio_pesticide": "Bio-Pesticide",
        "smart_irrigation": "💧 Smart Irrigation",
        "soil_nutrient_monitor": "🌾 Soil Nutrient Monitor",
        "via_drip": "L/ha via Drip",
        "water_saved": "Water Saved",
        "nitrogen": "Nitrogen (N)",
        "phosphorus": "Phosphorus (P)",
        "potassium": "Potassium (K)",
        "ph_level": "pH Level",
        "status_optimal": "✅ Optimal",
        "status_low": "⚠️ Low",
        "status_high": "🔵 High",
        "status_acidic": "⚠️ Acidic",
        "status_alkaline": "🔵 Alkaline",
        "sustainability_score": "Sustainability Score",
        "low_carbon": "Low Carbon Footprint",
        "efficient_water": "Efficient Water Usage",
        "better_soil": "Better Soil Health",
        "sustainable_practices": "Sustainable Practices",
        "voice_header": "🔊 Farmer Voice-Over Assistant (Listen in Your Language)",
        "voice_mode_label": "Voice Advisory Mode",
        "mode_quick": "Quick Summary",
        "mode_full": "Full Advisory",
        "mode_treatment": "Crop & Bio-Treatment",
        "mode_irrigation": "Irrigation & Soil",
        "slow_clear": "Slow / Clear Voice",
        "auto_speak": "Auto-Speak on Update",
        "listen_btn": "🔊 Generate / Listen Voice",
        "script_caption": "Spoken Farmer Recommendation",
        "audio_ready": "Audio ready — press Play below to listen",
        "audio_offline_fallback": "Playing via browser voice fallback (offline mode)",
    },
    "te": {
        "lang_label": "🌐 రైతు భాష (Language)",
        "dashboard_title": "🌿 7. రైతు డాష్‌బోర్డ్ (వెబ్ / మొబైల్ యాప్)",
        "crop_health": "పంట ఆరోగ్యం",
        "soil_health": "నేల ఆరోగ్యం",
        "irrigation": "నీటిపారుదల",
        "predicted_yield": "అంచనా దిగుబడి",
        "tonnes": "టన్నులు",
        "t_per_ha": "టన్నులు/హె",
        "healthy": "ఆరోగ్యంగా ఉంది",
        "disease_prefix": "వ్యాధి",
        "soil_good": "మంచిది",
        "soil_low_n": "నత్రజని తక్కువ",
        "soil_acidic": "ఆమ్ల ఒత్తిడి",
        "soil_moderate": "మధ్యస్థం",
        "irrig_immediate": "తక్షణమే నీరు అవసరం",
        "irrig_6hrs": "6 గంటల్లో నీరు అవసరం",
        "irrig_optimal": "సరైన తేమ (నీరు అవసరం లేదు)",
        "crop_img_analysis": "పంట ఆకు చిత్ర విశ్లేషణ",
        "status_healthy": "స్థితి: ఆరోగ్యంగా ఉంది",
        "disease_detected": "వ్యాధి గుర్తించబడింది",
        "crop_label": "పంట",
        "confidence_label": "నమ్మకం",
        "ai_recommendations": "🤖 AI రైతు సిఫార్సులు",
        "organic_compost": "🌱 సేంద్రియ ఎరువు / కంపోస్ట్",
        "bio_pesticide": "జీవ క్రిమిసంహారకం",
        "smart_irrigation": "💧 స్మార్ట్ నీటిపారుదల",
        "soil_nutrient_monitor": "🌾 నేల పోషకాల పర్యవేక్షణ",
        "via_drip": "లీ/హె డ్రిప్ ద్వారా",
        "water_saved": "ఆదా అయిన నీరు",
        "nitrogen": "నత్రజని (N)",
        "phosphorus": "భాస్వరం (P)",
        "potassium": "పొటాషియం (K)",
        "ph_level": "నేల pH స్థాయి",
        "status_optimal": "✅ సరైనది",
        "status_low": "⚠️ తక్కువ",
        "status_high": "🔵 ఎక్కువ",
        "status_acidic": "⚠️ ఆమ్లం",
        "status_alkaline": "🔵 క్షారం",
        "sustainability_score": "స్థిరత్వ స్కోరు",
        "low_carbon": "తక్కువ కార్బన్ ఉద్గారాలు",
        "efficient_water": "సమర్థవంతమైన నీటి వినియోగం",
        "better_soil": "మెరుగైన నేల ఆరోగ్యం",
        "sustainable_practices": "స్థిరమైన సేంద్రియ పద్ధతులు",
        "voice_header": "🔊 రైతు వాయిస్ అసిస్టెంట్ (మీ భాషలో వినండి)",
        "voice_mode_label": "వాయిస్ సలహా రకం",
        "mode_quick": "సంక్షిప్త సారాంశం",
        "mode_full": "పూర్తి సలహా",
        "mode_treatment": "పంట & సేంద్రియ చికిత్స",
        "mode_irrigation": "నీటిపారుదల & నేల",
        "slow_clear": "నెమ్మదిగా / స్పష్టంగా వినండి",
        "auto_speak": "మార్పు జరిగినప్పుడు స్వయంగా వినిపించు",
        "listen_btn": "🔊 వాయిస్ వినిపించు",
        "script_caption": "రైతుకు వినిపించే సిఫార్సు",
        "audio_ready": "తెలుగు ఆడియో సిద్ధంగా ఉంది — వినడానికి Play నొక్కండి",
        "audio_offline_fallback": "బ్రౌజర్ వాయిస్ ద్వారా వినిపించబడుతోంది (ఆఫ్‌లైన్)",
    },
    "hi": {
        "lang_label": "🌐 किसान भाषा (Language)",
        "dashboard_title": "🌿 7. किसान डैशबोर्ड (वेब / मोबाइल ऐप)",
        "crop_health": "फसल स्वास्थ्य",
        "soil_health": "मिट्टी स्वास्थ्य",
        "irrigation": "सिंचाई",
        "predicted_yield": "अनुमानित उपज",
        "tonnes": "टन",
        "t_per_ha": "टन/हेक्टेयर",
        "healthy": "स्वस्थ",
        "disease_prefix": "रोग",
        "soil_good": "अच्छा",
        "soil_low_n": "नाइट्रोजन कम",
        "soil_acidic": "अम्लीय तनाव",
        "soil_moderate": "मध्यम",
        "irrig_immediate": "तुरंत सिंचाई आवश्यक",
        "irrig_6hrs": "6 घंटे में सिंचाई आवश्यक",
        "irrig_optimal": "उचित नमी (सिंचाई नहीं चाहिए)",
        "crop_img_analysis": "फसल पत्ती छवि विश्लेषण",
        "status_healthy": "स्थिति: स्वस्थ",
        "disease_detected": "रोग की पहचान हुई",
        "crop_label": "फसल",
        "confidence_label": "विश्वास स्तर",
        "ai_recommendations": "🤖 AI किसान सिफारिशें",
        "organic_compost": "🌱 जैविक खाद / कम्पोस्ट",
        "bio_pesticide": "जैव कीटनाशक",
        "smart_irrigation": "💧 स्मार्ट सिंचाई",
        "soil_nutrient_monitor": "🌾 मिट्टी पोषक तत्व निगरानी",
        "via_drip": "ली/हेक्टेयर ड्रिप द्वारा",
        "water_saved": "पानी की बचत",
        "nitrogen": "नाइट्रोजन (N)",
        "phosphorus": "फॉस्फोरस (P)",
        "potassium": "पोटैशियम (K)",
        "ph_level": "पीएच स्तर",
        "status_optimal": "✅ उचित",
        "status_low": "⚠️ कम",
        "status_high": "🔵 अधिक",
        "status_acidic": "⚠️ अम्लीय",
        "status_alkaline": "🔵 क्षारीय",
        "sustainability_score": "स्थिरता स्कोर",
        "low_carbon": "कम कार्बन फुटप्रिंट",
        "efficient_water": "कुशल जल उपयोग",
        "better_soil": "बेहतर मिट्टी स्वास्थ्य",
        "sustainable_practices": "टिकाऊ जैविक खेती",
        "voice_header": "🔊 किसान वॉइस असिस्टेंट (अपनी भाषा में सुनें)",
        "voice_mode_label": "वॉइस सलाह प्रकार",
        "mode_quick": "संक्षिप्त सारांश",
        "mode_full": "पूरी सलाह",
        "mode_treatment": "फसल और जैविक उपचार",
        "mode_irrigation": "सिंचाई और मिट्टी",
        "slow_clear": "धीमी और स्पष्ट आवाज़",
        "auto_speak": "अपडेट पर अपने आप सुनें",
        "listen_btn": "🔊 सलाह सुनें",
        "script_caption": "किसान के लिए बोली जाने वाली सलाह",
        "audio_ready": "ऑडियो तैयार है — सुनने के लिए Play दबाएँ",
        "audio_offline_fallback": "ब्राउज़र वॉइस के माध्यम से चलाया जा रहा है",
    },
    "ta": {
        "lang_label": "🌐 விவசாயி மொழி (Language)",
        "dashboard_title": "🌿 7. விவசாயி டாஷ்போர்டு (வெப் / மொபைல்)",
        "crop_health": "பயிர் நலம்",
        "soil_health": "மண் வளம்",
        "irrigation": "நீர்ப்பாசனம்",
        "predicted_yield": "கணிக்கப்பட்ட மகசூல்",
        "tonnes": "டன்கள்",
        "t_per_ha": "டன்/ஹெ",
        "healthy": "ஆரோக்கியமானது",
        "disease_prefix": "நோய்",
        "soil_good": "நல்லது",
        "soil_low_n": "நைட்ரஜன் குறைவு",
        "soil_acidic": "அமில நிலை",
        "soil_moderate": "மிதமானது",
        "irrig_immediate": "உடனே நீர் தேவை",
        "irrig_6hrs": "6 மணி நேரத்தில் தேவை",
        "irrig_optimal": "சரியான ஈரப்பதம்",
        "crop_img_analysis": "பயிர் இலை ஆய்வு",
        "status_healthy": "நிலை: ஆரோக்கியம்",
        "disease_detected": "நோய் கண்டறியப்பட்டது",
        "crop_label": "பயிர்",
        "confidence_label": "நம்பகத்தன்மை",
        "ai_recommendations": "🤖 AI பரிந்துரைகள்",
        "organic_compost": "🌱 இயற்கை உரம்",
        "bio_pesticide": "உயிர் பூச்சிக்கொல்லி",
        "smart_irrigation": "💧 ஸ்மார்ட் நீர்ப்பாசனம்",
        "soil_nutrient_monitor": "🌾 மண் சத்து கண்காணிப்பு",
        "via_drip": "லி/ஹெ சொட்டு நீர்",
        "water_saved": "சேமித்த நீர்",
        "nitrogen": "நைட்ரஜன் (N)",
        "phosphorus": "பாஸ்பரஸ் (P)",
        "potassium": "பொட்டாசியம் (K)",
        "ph_level": "pH அளவு",
        "status_optimal": "✅ சிறந்தது",
        "status_low": "⚠️ குறைவு",
        "status_high": "🔵 அதிகம்",
        "status_acidic": "⚠️ அமிலம்",
        "status_alkaline": "🔵 காரம்",
        "sustainability_score": "நிலைத்தன்மை மதிப்பெண்",
        "low_carbon": "குறைந்த கார்பன்",
        "efficient_water": "சிறந்த நீர் பயன்பாடு",
        "better_soil": "நல்ல மண் வளம்",
        "sustainable_practices": "இயற்கை விவசாயம்",
        "voice_header": "🔊 விவசாயி குரல் உதவியாளர் (உங்கள் மொழியில் கேளுங்கள்)",
        "voice_mode_label": "குரல் ஆலோசனை வகை",
        "mode_quick": "சுருக்கமான தகவல்",
        "mode_full": "முழு ஆலோசனை",
        "mode_treatment": "பயிர் & இயற்கை சிகிச்சை",
        "mode_irrigation": "நீர்ப்பாசனம் & மண்",
        "slow_clear": "மெதுவான / தெளிவான குரல்",
        "auto_speak": "மாற்றும்போது தானாக வாசி",
        "listen_btn": "🔊 குரலில் கேளுங்கள்",
        "script_caption": "விவசாயிக்கான குரல் பரிந்துரை",
        "audio_ready": "ஆடியோ தயார் — கேட்க Play அழுத்தவும்",
        "audio_offline_fallback": "உலாவி குரல் மூலம் ஒலிக்கிறது",
    },
    "kn": {
        "lang_label": "🌐 ರೈತರ ಭಾಷೆ (Language)",
        "dashboard_title": "🌿 7. ರೈತ ಡ್ಯಾಶ್‌ಬೋರ್ಡ್ (ವೆಬ್ / ಮೊಬೈಲ್)",
        "crop_health": "ಬೆಳೆ ಆರೋಗ್ಯ",
        "soil_health": "ಮಣ್ಣಿನ ಆರೋಗ್ಯ",
        "irrigation": "ನೀರಾವರಿ",
        "predicted_yield": "ಅಂದಾಜು ಇಳುವರಿ",
        "tonnes": "ಟನ್‌ಗಳು",
        "t_per_ha": "ಟನ್/ಹೆ",
        "healthy": "ಆರೋಗ್ಯಕರ",
        "disease_prefix": "ರೋಗ",
        "soil_good": "ಉತ್ತಮ",
        "soil_low_n": "ಸಾರಜನಕ ಕೊರತೆ",
        "soil_acidic": "ಆಮ್ಲೀಯ ಒತ್ತಡ",
        "soil_moderate": "ಮಧ್ಯಮ",
        "irrig_immediate": "ತಕ್ಷಣ ನೀರು ಅಗತ್ಯ",
        "irrig_6hrs": "6 ಗಂಟೆಯಲ್ಲಿ ಅಗತ್ಯ",
        "irrig_optimal": "ಸೂಕ್ತ ತೇವಾಂಶ",
        "crop_img_analysis": "ಬೆಳೆ ಎಲೆ ವಿಶ್ಲೇಷಣೆ",
        "status_healthy": "ಸ್ಥಿತಿ: ಆರೋಗ್ಯಕರ",
        "disease_detected": "ರೋಗ ಪತ್ತೆಯಾಗಿದೆ",
        "crop_label": "ಬೆಳೆ",
        "confidence_label": "ವಿಶ್ವಾಸ",
        "ai_recommendations": "🤖 AI ರೈತ ಸಲಹೆಗಳು",
        "organic_compost": "🌱 ಸಾವಯವ ಗೊಬ್ಬರ",
        "bio_pesticide": "ಜೈವಿಕ ಕೀಟನಾಶಕ",
        "smart_irrigation": "💧 ಸ್ಮಾರ್ಟ್ ನೀರಾವರಿ",
        "soil_nutrient_monitor": "🌾 ಮಣ್ಣಿನ ಪೋಷಕಾಂಶಗಳು",
        "via_drip": "ಲೀ/ಹೆ ಹನಿ ನೀರಾವರಿ",
        "water_saved": "ನೀರು ಉಳಿತಾಯ",
        "nitrogen": "ಸಾರಜನಕ (N)",
        "phosphorus": "ರಂಜಕ (P)",
        "potassium": "ಪೊಟ್ಯಾಸಿಯಮ್ (K)",
        "ph_level": "pH ಮಟ್ಟ",
        "status_optimal": "✅ ಸೂಕ್ತ",
        "status_low": "⚠️ ಕಡಿಮೆ",
        "status_high": "🔵 ಹೆಚ್ಚು",
        "status_acidic": "⚠️ ಆಮ್ಲೀಯ",
        "status_alkaline": "🔵 ಕ್ಷಾರೀಯ",
        "sustainability_score": "ಸ್ಥಿರತೆ ಸ್ಕೋರ್",
        "low_carbon": "ಕಡಿಮೆ ಕಾರ್ಬನ್",
        "efficient_water": "ಸಮರ್ಥ ನೀರು ಬಳಕೆ",
        "better_soil": "ಉತ್ತಮ ಮಣ್ಣಿನ ಆರೋಗ್ಯ",
        "sustainable_practices": "ಸುಸ್ಥಿರ ಸಾವಯವ ಕೃಷಿ",
        "voice_header": "🔊 ರೈತ ಧ್ವನಿ ಸಹಾಯಕ (ನಿಮ್ಮ ಭಾಷೆಯಲ್ಲಿ ಕೇಳಿ)",
        "voice_mode_label": "ಧ್ವನಿ ಸಲಹೆ ವಿಧಾನ",
        "mode_quick": "ಸಂಕ್ಷಿಪ್ತ ಸಾರಾಂಶ",
        "mode_full": "ಪೂರ್ಣ ಸಲಹೆ",
        "mode_treatment": "ಬೆಳೆ ಮತ್ತು ಸಾವಯವ ಚಿಕಿತ್ಸೆ",
        "mode_irrigation": "ನೀರಾವರಿ ಮತ್ತು ಮಣ್ಣು",
        "slow_clear": "ನಿಧಾನ / ಸ್ಪಷ್ಟ ಧ್ವನಿ",
        "auto_speak": "ಬದಲಾದಾಗ ಸ್ವಯಂ ಓದು",
        "listen_btn": "🔊 ಧ್ವನಿಯಲ್ಲಿ ಕೇಳಿ",
        "script_caption": "ರೈತರಿಗೆ ಧ್ವನಿ ಸಲಹೆ",
        "audio_ready": "ಆಡಿಯೋ ಸಿದ್ಧವಾಗಿದೆ — ಕೇಳಲು Play ಒತ್ತಿರಿ",
        "audio_offline_fallback": "ಬ್ರೌಸರ್ ಧ್ವನಿಯಲ್ಲಿ ಪ್ಲೇ ಆಗುತ್ತಿದೆ",
    },
    "mr": {
        "lang_label": "🌐 शेतकरी भाषा (Language)",
        "dashboard_title": "🌿 7. शेतकरी डॅशबोर्ड (वेब / मोबाईल)",
        "crop_health": "पीक आरोग्य",
        "soil_health": "माती आरोग्य",
        "irrigation": "सिंचन",
        "predicted_yield": "अंदाजित उत्पादन",
        "tonnes": "टन",
        "t_per_ha": "टन/हे",
        "healthy": "निरोगी",
        "disease_prefix": "रोग",
        "soil_good": "चांगली",
        "soil_low_n": "नायट्रोजन कमी",
        "soil_acidic": "आम्लीय ताण",
        "soil_moderate": "मध्यम",
        "irrig_immediate": "तातडीने पाणी आवश्यक",
        "irrig_6hrs": "6 तासांत पाणी आवश्यक",
        "irrig_optimal": "योग्य ओलावा (पाणी नको)",
        "crop_img_analysis": "पीक पान तपासणी",
        "status_healthy": "स्थिती: निरोगी",
        "disease_detected": "रोग आढळला",
        "crop_label": "पीक",
        "confidence_label": "अचूकता",
        "ai_recommendations": "🤖 AI शेतकरी शिफारसी",
        "organic_compost": "🌱 सेंद्रिय खत / कंपोस्ट",
        "bio_pesticide": "जैविक कीटकनाशक",
        "smart_irrigation": "💧 स्मार्ट सिंचन",
        "soil_nutrient_monitor": "🌾 मातीतील अन्नद्रव्ये",
        "via_drip": "लि/हे ठिबकद्वारे",
        "water_saved": "पाण्याची बचत",
        "nitrogen": "नायट्रोजन (N)",
        "phosphorus": "फॉस्फरस (P)",
        "potassium": "पोटॅशियम (K)",
        "ph_level": "pH पातळी",
        "status_optimal": "✅ योग्य",
        "status_low": "⚠️ कमी",
        "status_high": "🔵 जास्त",
        "status_acidic": "⚠️ आम्लीय",
        "status_alkaline": "🔵 अल्कधर्मी",
        "sustainability_score": "शाश्वतता गुण",
        "low_carbon": "कमी कार्बन उत्सर्जन",
        "efficient_water": "कार्यक्षम पाणी वापर",
        "better_soil": "उत्तम माती आरोग्य",
        "sustainable_practices": "शाश्वत सेंद्रिय शेती",
        "voice_header": "🔊 शेतकरी व्हॉइस असिस्टंट (तुमच्या भाषेत ऐका)",
        "voice_mode_label": "व्हॉइस सल्ला प्रकार",
        "mode_quick": "थोडक्यात सारांश",
        "mode_full": "संपूर्ण सल्ला",
        "mode_treatment": "पीक आणि सेंद्रिय उपचार",
        "mode_irrigation": "सिंचन आणि माती",
        "slow_clear": "हळू / स्पष्ट आवाज",
        "auto_speak": "बदलल्यावर आपोआप ऐकवा",
        "listen_btn": "🔊 सल्ला ऐका",
        "script_caption": "शेतकऱ्यांसाठी बोललेला सल्ला",
        "audio_ready": "ऑडिओ तयार आहे — ऐकण्यासाठी Play दाबा",
        "audio_offline_fallback": "ब्राउझर आवाजाद्वारे प्ले होत आहे",
    },
}


def get_lang_meta(language_name: str) -> Dict[str, str]:
    """Returns metadata (code, bcp47, gtts_lang) for a selected language name."""
    return LANGUAGE_OPTIONS.get(language_name, LANGUAGE_OPTIONS["English"])


def get_ui_strings(language_name: str) -> Dict[str, str]:
    """Returns localized UI strings for the selected language."""
    code = get_lang_meta(language_name)["code"]
    return UI_TRANSLATIONS.get(code, UI_TRANSLATIONS["en"])


@st.cache_data(show_spinner=False, ttl=86400)
def translate_texts_batch(texts: tuple, target_lang_code: str) -> List[str]:
    """
    Translates a tuple of English texts into target_lang_code and caches results.
    Falls back cleanly to the original English texts if offline or unavailable.
    """
    items = list(texts)
    if target_lang_code == "en" or not items or not HAS_TRANSLATOR:
        return items

    non_empty_indices = [i for i, t in enumerate(items) if t and str(t).strip()]
    if not non_empty_indices:
        return items

    to_translate = [str(items[i]).strip() for i in non_empty_indices]
    try:
        translator = GoogleTranslator(source="en", target=target_lang_code)
        translated = translator.translate_batch(to_translate)
        result = list(items)
        for idx, tr_text in zip(non_empty_indices, translated):
            if tr_text and str(tr_text).strip():
                result[idx] = str(tr_text).strip()
        return result
    except Exception:
        # Fallback: try single translations or return original
        result = list(items)
        try:
            translator = GoogleTranslator(source="en", target=target_lang_code)
            for idx in non_empty_indices:
                try:
                    tr = translator.translate(str(items[idx]).strip())
                    if tr:
                        result[idx] = str(tr).strip()
                except Exception:
                    pass
        except Exception:
            pass
        return result


def translate_text(text: str, target_lang_code: str) -> str:
    """Translates a single string into target_lang_code with caching."""
    if not text or target_lang_code == "en":
        return text
    return translate_texts_batch((text,), target_lang_code)[0]


def get_localized_advisory(
    class_name: str,
    base_adv: Dict[str, Any],
    language_name: str,
    clean_speech_fn=None,
) -> Dict[str, str]:
    """
    Returns localized crop, disease, type, symptoms, organic_fertilizer,
    bio_pesticide, bio_agent, and cultural_practices for the farmer's language.
    Uses built-in native tables for Telugu & Hindi (zero network/rate-limit risk),
    and cached translation fallback for Tamil/Kannada/Marathi.
    """
    lang_code = get_lang_meta(language_name)["code"]
    if lang_code == "en":
        return {
            "crop": str(base_adv.get("crop", "")),
            "disease": str(base_adv.get("disease", "")),
            "type": str(base_adv.get("type", "General Condition")),
            "symptoms": str(base_adv.get("symptoms", "")),
            "organic_fertilizer": str(base_adv.get("organic_fertilizer", "")),
            "bio_pesticide": str(base_adv.get("bio_pesticide", "")),
            "bio_agent": str(base_adv.get("bio_agent", "")),
            "cultural_practices": str(base_adv.get("cultural_practices", "")),
        }

    built_in = farmer_remedies_i18n.get_localized_remedy(class_name, base_adv, lang_code)
    if built_in:
        return built_in

    fields = [
        "crop",
        "disease",
        "type",
        "symptoms",
        "organic_fertilizer",
        "bio_pesticide",
        "bio_agent",
        "cultural_practices",
    ]
    raw_vals = []
    for f in fields:
        val = str(base_adv.get(f, ""))
        if clean_speech_fn and f in ("symptoms", "organic_fertilizer", "bio_pesticide", "bio_agent", "cultural_practices"):
            val = clean_speech_fn(val)
        raw_vals.append(val)

    translated = translate_texts_batch(tuple(raw_vals), lang_code)
    return dict(zip(fields, translated))


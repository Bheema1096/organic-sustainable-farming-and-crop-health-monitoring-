"""
GreenAI Organic Bio-Advisory Engine
====================================
Project: GreenAI - AI-Powered Sustainable Organic Farming and Crop Health Monitoring

This module houses the agricultural expert knowledge base covering all 38 crop
conditions in the PlantVillage dataset. For every diagnosed crop disease or condition,
it generates:
1. Agronomic symptoms and pathogen etiology (Fungal, Bacterial, Viral, Pest).
2. Organic bio-pesticides and bio-fungicides (Neem oil, Trichoderma, Pseudomonas).
3. Organic bio-fertilizers and compost formulas (Jeevamrutha, Panchagavya, Bio-NPK).
4. Cultural and preventive farm management practices.
5. Environmental impact & carbon mitigation rationale.
"""

from typing import Dict, Any


# ==============================================================================
# Comprehensive Knowledge Base for All 38 PlantVillage Classes
# ==============================================================================
CROP_DISEASE_REMEDIES: Dict[str, Dict[str, Any]] = {
    # ---------------- Insect & Pest Attacks ----------------
    "Crop___Insect_Pest_Damage": {
        "crop": "Foliage Crop (Chilli/Tomato/Vegetables)",
        "disease": "Insect Pest Attack (Leaf-Chewing Caterpillars & Pests)",
        "type": "Entomological Pest Attack",
        "symptoms": "Multiple shot-holes eaten through leaves, punctured foliage, notched leaf margins, chewed buds.",
        "bio_pesticide": "Neem Seed Kernel Extract (NSKE 5%) or Bacillus thuringiensis (Bt @ 2g/L) bio-spray.",
        "organic_fertilizer": "Foliar spray of Panchagavya (3%) and Vermiwash (10%) to trigger rapid vegetative regeneration.",
        "cultural_practices": "Install yellow/blue sticky traps and pheromone traps (10-12/acre); hand-pick caterpillars; spray late evening.",
        "bio_agent": "Beauveria bassiana (5g/L) entomopathogenic fungus and Trichogramma egg parasitoids.",
    },
    # ---------------- Apple (4 classes) ----------------
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease": "Apple Scab (Venturia inaequalis)",
        "type": "Fungal",
        "symptoms": "Olive-green to dark velvety spots on leaves; leaves turn yellow and drop prematurely.",
        "bio_pesticide": "Liquid copper soap fungicide or sulfur dust applied early in the morning.",
        "organic_fertilizer": "Well-cured compost rich in beneficial bacteria; avoid excess nitrogen to prevent succulent susceptible growth.",
        "cultural_practices": "Prune tree canopy for adequate air circulation and sunlight penetration; rake and compost fallen leaves.",
        "bio_agent": "Trichoderma harzianum soil inoculation to suppress overwintering fungal spores.",
    },
    "Apple___Black_rot": {
        "crop": "Apple",
        "disease": "Black Rot (Botryosphaeria obtusa)",
        "type": "Fungal",
        "symptoms": "Frog-eye leaf spots with brown centers and purple borders; canker formation on branches.",
        "bio_pesticide": "Bacillus subtilis bio-fungicide spray at petal fall; copper octanoate sprays.",
        "organic_fertilizer": "Aged cow manure and wood ash for potassium enhancement to strengthen cell walls.",
        "cultural_practices": "Prune out dead wood, mummified fruits, and cankered twigs; burn or bury infected wood.",
        "bio_agent": "Pseudomonas fluorescens root and foliar application.",
    },
    "Apple___Cedar_apple_rust": {
        "crop": "Apple",
        "disease": "Cedar Apple Rust (Gymnosporangium juniperi-virginianae)",
        "type": "Fungal",
        "symptoms": "Bright yellow-orange spots on the upper leaf surface; small raised pustules on the underside.",
        "bio_pesticide": "Sulfur-based organic spray applied when orange gelatinous galls appear on nearby cedar trees.",
        "organic_fertilizer": "Vermicompost tea foliar drench to boost systemic leaf immunity.",
        "cultural_practices": "Remove red cedar or juniper trees within a 500m radius of the orchard where feasible.",
        "bio_agent": "Trichoderma viride foliar treatment.",
    },
    "Apple___healthy": {
        "crop": "Apple",
        "disease": "Healthy Apple Foliage",
        "type": "Healthy",
        "symptoms": "Vibrant green leaves with uniform coloration, smooth margins, and robust photosynthetic tissue.",
        "bio_pesticide": "No pesticide needed. Preventative neem spray (0.5%) once monthly during humid monsoon months.",
        "organic_fertilizer": "Regular seasonal mulch with farmyard manure (FYM) and vermicompost (5 kg/tree).",
        "cultural_practices": "Maintain balanced drip irrigation and regular winter training/pruning.",
        "bio_agent": "Mycorrhizal fungi (VAM) applied around the drip line to optimize phosphorus uptake.",
    },

    # ---------------- Blueberry (1 class) ----------------
    "Blueberry___healthy": {
        "crop": "Blueberry",
        "disease": "Healthy Blueberry Foliage",
        "type": "Healthy",
        "symptoms": "Healthy deep-green waxy leaves with active vegetative vigor.",
        "bio_pesticide": "No pesticide required. Monitor for blueberry gall midge or fruit worms.",
        "organic_fertilizer": "Pine needle mulch or elemental sulfur to maintain acidic soil pH (4.5 - 5.5); organic fish emulsion.",
        "cultural_practices": "Keep soil evenly moist with drip irrigation; maintain a 3-4 inch organic bark mulch.",
        "bio_agent": "Ericoid mycorrhizal bio-inoculant.",
    },

    # ---------------- Cherry (2 classes) ----------------
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop": "Cherry",
        "disease": "Powdery Mildew (Podosphaera clandestina)",
        "type": "Fungal",
        "symptoms": "White powdery fungal coating on young leaves, curling upward, premature defoliation.",
        "bio_pesticide": "Dilute milk whey spray (10% milk, 90% water) or potassium bicarbonate (3g/L) foliar spray.",
        "organic_fertilizer": "Bone meal and kelp meal for phosphorus/potassium support; avoid high-nitrogen fertilizers.",
        "cultural_practices": "Prune crowded inner branches to maximize sunlight and airflow throughout the canopy.",
        "bio_agent": "Ampelomyces quisqualis hyperparasitic bio-control agent.",
    },
    "Cherry_(including_sour)___healthy": {
        "crop": "Cherry",
        "disease": "Healthy Cherry Foliage",
        "type": "Healthy",
        "symptoms": "Clean, glossy, dark green leaves with no lesions or powdering.",
        "bio_pesticide": "None needed. Preventive neem seed kernel extract (NSKE 5%) after fruit set.",
        "organic_fertilizer": "Decomposed farmyard manure and seaweed extract foliar spray.",
        "cultural_practices": "Maintain orchard floor cover crops (clover or vetch) to nourish soil organic matter.",
        "bio_agent": "Azotobacter and PSB (Phosphate Solubilizing Bacteria).",
    },

    # ---------------- Corn (4 classes) ----------------
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Corn (Maize)",
        "disease": "Gray Leaf Spot (Cercospora zeae-maydis)",
        "type": "Fungal",
        "symptoms": "Rectangular, brown to gray necrotic lesions bounded by leaf veins; blight expands under warm humidity.",
        "bio_pesticide": "Trichoderma harzianum foliar bio-spray; copper hydroxide organic formulation.",
        "organic_fertilizer": "Enriched vermicompost (2 tons/acre) with silicate amendments to thicken corn leaf cuticle.",
        "cultural_practices": "Rotate corn with non-grass legumes (soybean or cowpea); chop and bury post-harvest corn debris.",
        "bio_agent": "Pseudomonas fluorescens seed treatment (10g/kg seed).",
    },
    "Corn_(maize)___Common_rust_": {
        "crop": "Corn (Maize)",
        "disease": "Common Rust (Puccinia sorghi)",
        "type": "Fungal",
        "symptoms": "Golden-brown to cinnamon-brown powdery pustules on both upper and lower leaf surfaces.",
        "bio_pesticide": "Wettable sulfur spray (2g/L) or garlic-chili fermented bio-extract.",
        "organic_fertilizer": "Apply Panchagavya (3% foliar spray) at knee-high and tasseling stages.",
        "cultural_practices": "Plant early-maturing resistant native hybrids; avoid overhead sprinkler irrigation.",
        "bio_agent": "Bacillus pumilus bio-fungicide.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)",
        "disease": "Northern Corn Leaf Blight (Exserohilum turcicum)",
        "type": "Fungal",
        "symptoms": "Long, elliptical cigar-shaped grayish-green lesions (2 to 15 cm in length).",
        "bio_pesticide": "Copper oxychloride organic formulation or neem oil (10,000 ppm at 2ml/L).",
        "organic_fertilizer": "Jeevamrutha soil drench (200 L/acre) every 2 weeks during peak vegetative phase.",
        "cultural_practices": "Deep summer plowing to bury crop residues; minimum 2-year crop rotation.",
        "bio_agent": "Trichoderma viride mixed with FYM applied at sowing.",
    },
    "Corn_(maize)___healthy": {
        "crop": "Corn (Maize)",
        "disease": "Healthy Corn Foliage",
        "type": "Healthy",
        "symptoms": "Broad, vibrant dark-green leaves with sturdy stalks and vigorous vegetative development.",
        "bio_pesticide": "None needed. Install pheromone traps for fall armyworm monitoring.",
        "organic_fertilizer": "Basal application of enriched compost + Bio-NPK (Azospirillum + PSB + KMB).",
        "cultural_practices": "Intercrop with pulses (cowpea/green gram) for biological nitrogen fixation.",
        "bio_agent": "Vesicular Arbuscular Mycorrhiza (VAM) root inoculant.",
    },

    # ---------------- Grape (4 classes) ----------------
    "Grape___Black_rot": {
        "crop": "Grape",
        "disease": "Grape Black Rot (Guignardia bidwellii)",
        "type": "Fungal",
        "symptoms": "Small circular reddish-brown leaf spots with black fruiting specks (pycnidia); shriveled black mummified berries.",
        "bio_pesticide": "Bordeaux mixture (1%) or copper octanoate applied from early shoot growth to 4 weeks post-bloom.",
        "organic_fertilizer": "Organic compost with low free nitrogen; foliar potassium silicate.",
        "cultural_practices": "Prune vines onto high trellises for superior air drainage; remove all mummified grape clusters.",
        "bio_agent": "Trichoderma harzianum trunk and foliar spray.",
    },
    "Grape___Esca_(Black_Measles)": {
        "crop": "Grape",
        "disease": "Esca / Black Measles (Phaeomoniella chlamydospora complex)",
        "type": "Fungal Canker Complex",
        "symptoms": "Tiger-stripe leaf discoloration (chlorotic stripes between veins); dark purple spotting on berries.",
        "bio_pesticide": "Trichoderma-based wound protectant pastes applied directly onto pruning cuts.",
        "organic_fertilizer": "Humic acid and fulvic acid soil drenches to stimulate vine root regeneration.",
        "cultural_practices": "Prune vines only during dry winter weather; disinfect shears with 70% alcohol between vines.",
        "bio_agent": "Trichoderma atroviride pruning wound sealant.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape",
        "disease": "Isariopsis Leaf Blight (Pseudocercospora vitis)",
        "type": "Fungal",
        "symptoms": "Angular brown spots with distinct dark margins on older leaves, causing early senescence.",
        "bio_pesticide": "Neem seed kernel extract (NSKE 5%) combined with sulfur (1.5g/L).",
        "organic_fertilizer": "Vermicompost tea enriched with sea kelp.",
        "cultural_practices": "Canopy thinning to lower microclimate humidity around grape bunches.",
        "bio_agent": "Pseudomonas fluorescens foliar spray.",
    },
    "Grape___healthy": {
        "crop": "Grape",
        "disease": "Healthy Grape Foliage",
        "type": "Healthy",
        "symptoms": "Smooth, expansive, palmately lobed green leaves supporting healthy cluster development.",
        "bio_pesticide": "None needed. Preventative organic sulfur dust before high humidity periods.",
        "organic_fertilizer": "Annual application of aged cattle manure and bio-fertilizer consortium.",
        "cultural_practices": "Maintain shoot positioning and regular leaf canopy management.",
        "bio_agent": "Endophytic mycorrhizae for drought and salinity resilience.",
    },

    # ---------------- Orange (1 class) ----------------
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop": "Orange (Citrus)",
        "disease": "Citrus Greening / Huanglongbing (Candidatus Liberibacter)",
        "type": "Bacterial (Vector: Asian Citrus Psyllid)",
        "symptoms": "Asymmetrical blotchy leaf mottle; yellowing of leaf veins; small, lopsided bitter fruits.",
        "bio_pesticide": "Cold-pressed neem oil (1%) or horticultural mineral oil sprays to eradicate the insect vector (psyllids).",
        "organic_fertilizer": "Intensive micronutrient foliar drench: Zinc, Iron, Manganese, Boron in chelated organic form.",
        "cultural_practices": "Immediately rogue and destroy severely infected trees; install yellow sticky insect traps.",
        "bio_agent": "Tamarixia radiata parasitoid wasp for biological control of the citrus psyllid.",
    },

    # ---------------- Peach (2 classes) ----------------
    "Peach___Bacterial_spot": {
        "crop": "Peach",
        "disease": "Bacterial Spot (Xanthomonas arboricola pv. pruni)",
        "type": "Bacterial",
        "symptoms": "Small water-soaked angular leaf spots turning purple-black; centers drop out giving a shot-hole appearance.",
        "bio_pesticide": "Copper sulfate pentahydrate organic sprays during dormancy; bacteriophage foliar treatment.",
        "organic_fertilizer": "Balanced compost with trace minerals; avoid excess nitrogen.",
        "cultural_practices": "Plant windbreaks on sandy soils to prevent wind abrasion that allows bacterial entry.",
        "bio_agent": "Bacillus amyloliquefaciens biocontrol spray.",
    },
    "Peach___healthy": {
        "crop": "Peach",
        "disease": "Healthy Peach Foliage",
        "type": "Healthy",
        "symptoms": "Lanceolate, glossy green leaves with serrated margins and strong vegetative shoots.",
        "bio_pesticide": "None needed. Winter dormant oil spray to control scale insects.",
        "organic_fertilizer": "Well-rotted farmyard manure (10 kg/tree) in late autumn.",
        "cultural_practices": "Open-center pruning to maximize sunlight into the inner canopy.",
        "bio_agent": "Vesicular Arbuscular Mycorrhiza (VAM).",
    },

    # ---------------- Bell Pepper (2 classes) ----------------
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease": "Bacterial Spot (Xanthomonas campestris)",
        "type": "Bacterial",
        "symptoms": "Small, circular to irregular water-soaked spots with dark brown centers and yellow halos.",
        "bio_pesticide": "Copper soap (copper octanoate) combined with Bacillus subtilis.",
        "organic_fertilizer": "Vermicompost enriched with bio-fertilizers; foliar humic acid.",
        "cultural_practices": "Use drip irrigation instead of overhead sprinklers; never work in fields when leaves are wet.",
        "bio_agent": "Pseudomonas fluorescens (10g/L) root dipping and foliar spray.",
    },
    "Pepper,_bell___healthy": {
        "crop": "Bell Pepper",
        "disease": "Healthy Bell Pepper Foliage",
        "type": "Healthy",
        "symptoms": "Rich green, smooth leaves with no blemishes, supporting robust flowering and fruiting.",
        "bio_pesticide": "None needed. Monitor for thrips, mites, and aphids with blue and yellow sticky cards.",
        "organic_fertilizer": "Vermicompost (2 tons/acre) + Panchagavya (3%) at 15-day intervals.",
        "cultural_practices": "Organic straw or plastic mulch to preserve soil moisture and suppress weeds.",
        "bio_agent": "Azospirillum and Phosphate Solubilizing Bacteria (PSB).",
    },

    # ---------------- Potato (3 classes) ----------------
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease": "Early Blight (Alternaria solani)",
        "type": "Fungal",
        "symptoms": "Characteristic target-board concentric brown rings surrounded by chlorotic yellow halos on older leaves.",
        "bio_pesticide": "Neem oil (5ml/L) or copper oxychloride (2.5g/L) spray at initial sign of concentric spots.",
        "organic_fertilizer": "Foliar spray of fermented cow urine (10%) and vermiwash to fortify plant immune response.",
        "cultural_practices": "Practice 3-year crop rotation avoiding Solanaceae family; hill potatoes well to protect tubers.",
        "bio_agent": "Trichoderma harzianum seed tuber treatment (10g/kg tuber).",
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease": "Late Blight (Phytophthora infestans)",
        "type": "Oomycete / Water Mold",
        "symptoms": "Large, dark water-soaked lesions spreading rapidly; white cottony fungal growth on underside in damp weather.",
        "bio_pesticide": "Bordeaux mixture (1%) or copper hydroxide spray immediately; horsetail (Equisetum) decoction.",
        "organic_fertilizer": "Wood ash and potassium sulfate to harden leaf tissue.",
        "cultural_practices": "Destroy infected haulms 2 weeks before harvest; provide wide row spacing for canopy ventilation.",
        "bio_agent": "Bacillus subtilis strain QST 713 bio-fungicide.",
    },
    "Potato___healthy": {
        "crop": "Potato",
        "disease": "Healthy Potato Foliage",
        "type": "Healthy",
        "symptoms": "Compound leaves with rich emerald green color, vigorous stolon and tuber initiation.",
        "bio_pesticide": "None needed. Preventative prophylactic neem spray.",
        "organic_fertilizer": "Farmyard manure (10 tons/acre) incorporated during land preparation + Bio-NPK.",
        "cultural_practices": "Earthing up at 30 and 45 days after planting.",
        "bio_agent": "Rhizobium and Mycorrhizae consortium.",
    },

    # ---------------- Raspberry (1 class) ----------------
    "Raspberry___healthy": {
        "crop": "Raspberry",
        "disease": "Healthy Raspberry Foliage",
        "type": "Healthy",
        "symptoms": "Healthy serrated composite leaves with clean whitish undersides.",
        "bio_pesticide": "None required. Organic spinosad if fruit worms appear.",
        "organic_fertilizer": "Leaf mold compost and fish hydrolysate.",
        "cultural_practices": "Trellising canes and pruning old fruited floricanes to the ground in autumn.",
        "bio_agent": "Mycorrhizal root inoculant.",
    },

    # ---------------- Soybean (1 class) ----------------
    "Soybean___healthy": {
        "crop": "Soybean",
        "disease": "Healthy Soybean Foliage",
        "type": "Healthy",
        "symptoms": "Trifoliate deep green leaves with active biological nitrogen nodulation on roots.",
        "bio_pesticide": "None required. Use yellow sticky traps for whitefly surveillance.",
        "organic_fertilizer": "Phosphorus-rich organic manure (PROM) and rock phosphate.",
        "cultural_practices": "Inoculate seeds with Rhizobium japonicum before sowing for high root nodulation.",
        "bio_agent": "Bradyrhizobium japonicum and PSB.",
    },

    # ---------------- Squash (1 class) ----------------
    "Squash___Powdery_mildew": {
        "crop": "Squash",
        "disease": "Powdery Mildew (Podosphaera xanthii)",
        "type": "Fungal",
        "symptoms": "Talcum powder-like white spots covering both surfaces of broad squash leaves; early drying of leaves.",
        "bio_pesticide": "Potassium bicarbonate (3g/L) + horticultural soap, or diluted sour buttermilk spray (1:10).",
        "organic_fertilizer": "Vermicompost enriched with sea kelp; avoid excessive quick-release nitrogen.",
        "cultural_practices": "Water strictly at soil level using drip emitters; space plants at least 3-4 feet apart.",
        "bio_agent": "Ampelomyces quisqualis bio-fungicide.",
    },

    # ---------------- Strawberry (2 classes) ----------------
    "Strawberry___Leaf_scorch": {
        "crop": "Strawberry",
        "disease": "Leaf Scorch (Diplocarpon earlianum)",
        "type": "Fungal",
        "symptoms": "Numerous small, irregular purple blotches coalescing to give leaves a scorched, burnt appearance.",
        "bio_pesticide": "Copper octanoate organic spray or sulfur dust applied in early spring.",
        "organic_fertilizer": "Composted poultry manure (well-cured) and bone meal.",
        "cultural_practices": "Renovate strawberry beds after harvest; remove old diseased leaves; renew straw mulch.",
        "bio_agent": "Trichoderma harzianum crown drench.",
    },
    "Strawberry___healthy": {
        "crop": "Strawberry",
        "disease": "Healthy Strawberry Foliage",
        "type": "Healthy",
        "symptoms": "Glossy trifoliate green leaves with vibrant crowns and active runner production.",
        "bio_pesticide": "None needed. Release predatory mites (Phytoseiulus persimilis) for spider mite biological control.",
        "organic_fertilizer": "Clean organic straw mulch + vermicompost top dressing.",
        "cultural_practices": "Drip irrigation under black biodegradable mulch.",
        "bio_agent": "Mycorrhizae and Azotobacter.",
    },

    # ---------------- Tomato (10 classes) ----------------
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "disease": "Bacterial Spot (Xanthomonas perforans)",
        "type": "Bacterial",
        "symptoms": "Small, dark, greasy water-soaked spots with yellow halos; leaves turn yellow and drop.",
        "bio_pesticide": "Copper hydroxide organic spray combined with Bacillus amyloliquefaciens.",
        "organic_fertilizer": "Jeevamrutha (200 L/acre) soil application; foliar vermiwash.",
        "cultural_practices": "Disinfect stakes and trellises; never touch or harvest wet plants; drip irrigate.",
        "bio_agent": "Pseudomonas fluorescens seed and foliar spray.",
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease": "Early Blight (Alternaria linariae)",
        "type": "Fungal",
        "symptoms": "Target-like concentric brown rings starting on bottom leaves; yellowing around lesions.",
        "bio_pesticide": "Neem oil (5ml/L) or copper octanoate; fermented ginger-garlic extract.",
        "organic_fertilizer": "Bone meal for phosphorus; composted farmyard manure.",
        "cultural_practices": "Prune bottom 12 inches of leaves from ground to prevent soil splash; apply straw mulch.",
        "bio_agent": "Trichoderma viride (5g/L) foliar spray.",
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease": "Late Blight (Phytophthora infestans)",
        "type": "Oomycete / Water Mold",
        "symptoms": "Greasy, dark water-soaked patches on leaves that collapse rapidly; white mildew underside in wet weather.",
        "bio_pesticide": "Bordeaux mixture (1%) or copper sulfate spray; remove and bury infected plants immediately.",
        "organic_fertilizer": "Potassium-rich wood ash and seaweed extract to thicken cuticle.",
        "cultural_practices": "Grow tomatoes under protective high tunnels or rain shelters; space widely for air movement.",
        "bio_agent": "Bacillus subtilis strain QST 713.",
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato",
        "disease": "Leaf Mold (Passalora fulva)",
        "type": "Fungal",
        "symptoms": "Pale greenish-yellow spots on upper leaf surface with olive-brown velvety mold on underside.",
        "bio_pesticide": "Potassium bicarbonate spray or bio-sulfur.",
        "organic_fertilizer": "Vermicompost; avoid excessive vegetative nitrogen.",
        "cultural_practices": "Vigorously ventilate greenhouses; maintain relative humidity below 85%.",
        "bio_agent": "Trichoderma harzianum bio-fungicide.",
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato",
        "disease": "Septoria Leaf Spot (Septoria lycopersici)",
        "type": "Fungal",
        "symptoms": "Small, circular spots with dark brown margins and gray or tan centers containing tiny black specks.",
        "bio_pesticide": "Copper fungicide spray or fermented cow urine spray (1:10 dilution).",
        "organic_fertilizer": "Well-aerated compost tea.",
        "cultural_practices": "Strip lower leaves as tomato plant grows; mulch heavily to stop rain splash.",
        "bio_agent": "Pseudomonas fluorescens root and foliar treatment.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato",
        "disease": "Two-Spotted Spider Mite (Tetranychus urticae)",
        "type": "Arachnid Pest",
        "symptoms": "Fine yellow or white stippling on leaf surface; fine silken webbing on undersides; leaves turn bronze and dry up.",
        "bio_pesticide": "Cold-pressed neem oil (5ml/L) or insecticidal potassium soap spray; wash undersides of leaves with water jet.",
        "organic_fertilizer": "Foliar silica spray to reinforce leaf epidermal cell toughness.",
        "cultural_practices": "Maintain adequate soil moisture; mites thrive in hot, dry, dusty environments.",
        "bio_agent": "Predatory mites (Phytoseiulus persimilis or Neoseiulus californicus).",
    },
    "Tomato___Target_Spot": {
        "crop": "Tomato",
        "disease": "Target Spot (Corynespora cassiicola)",
        "type": "Fungal",
        "symptoms": "Brown circular lesions with concentric rings; pinpoint centers that crack and tear.",
        "bio_pesticide": "Copper soap spray or biological Bacillus amyloliquefaciens.",
        "organic_fertilizer": "Organic vermicompost and rock phosphate.",
        "cultural_practices": "Stake and prune suckers to promote air circulation; remove diseased crop residue.",
        "bio_agent": "Trichoderma viride soil amendment.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato",
        "disease": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "type": "Viral (Vector: Bemisia tabaci / Whitefly)",
        "symptoms": "Severe stunting; leaves curl upward and inward with marked yellowing (chlorosis) along margins; bushy appearance.",
        "bio_pesticide": "Neem oil (1%) or yellow sticky traps to control the whitefly insect vector; spray sour buttermilk.",
        "organic_fertilizer": "Panchagavya (3%) foliar spray to stimulate plant vigor; foliar zinc and magnesium.",
        "cultural_practices": "Install 50-mesh insect-proof netting in nurseries; rogue out infected plants immediately.",
        "bio_agent": "Beauveria bassiana entomopathogenic fungal bio-spray against whiteflies.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato",
        "disease": "Tomato Mosaic Virus (ToMV)",
        "type": "Viral (Mechanical Transmission)",
        "symptoms": "Mottling of leaves with alternating light and dark green areas; blistering and fern-like leaf distortion.",
        "bio_pesticide": "No cure for viral infections. Spray skim milk (20% solution) to prevent mechanical transmission.",
        "organic_fertilizer": "Compost enriched with humic acid to sustain unaffected branches.",
        "cultural_practices": "Wash hands with soap and water before handling plants; ban tobacco use near greenhouse; rogue infected plants.",
        "bio_agent": "Pseudomonas putida to induce systemic acquired resistance (SAR).",
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "disease": "Healthy Tomato Foliage",
        "type": "Healthy",
        "symptoms": "Rich green, vibrant, aromatic foliage with strong apical growth and healthy flower clusters.",
        "bio_pesticide": "None needed. Preventative prophylactic neem spray (3ml/L) every 15 days.",
        "organic_fertilizer": "Vermicompost (500g/plant) + Bio-NPK (Azotobacter, PSB, KMB) at planting and flowering.",
        "cultural_practices": "Regular staking, pruning suckers, mulching with straw, and consistent drip irrigation.",
        "bio_agent": "Trichoderma harzianum and VAM root zone inoculation.",
    },
}


def get_advisory_for_class(class_name: str) -> Dict[str, Any]:
    """
    Retrieves the complete agronomic advisory and organic remedy plan for a given class.
    """
    if class_name in CROP_DISEASE_REMEDIES:
        return CROP_DISEASE_REMEDIES[class_name]

    # Fallback if class name formatting varies
    for key, data in CROP_DISEASE_REMEDIES.items():
        if key.lower() == class_name.lower():
            return data

    # Generic fallback
    return {
        "crop": class_name.split("___")[0].replace("_", " "),
        "disease": class_name.split("___")[-1].replace("_", " "),
        "type": "General Condition",
        "symptoms": "Leaf exhibiting abnormal discoloration or lesions.",
        "bio_pesticide": "Neem oil (5ml/L) organic spray with mild soap emulsifier.",
        "organic_fertilizer": "Enriched vermicompost and Jeevamrutha soil application.",
        "cultural_practices": "Ensure proper drip irrigation, weed control, and canopy airflow.",
        "bio_agent": "Trichoderma viride bio-fungicide.",
    }

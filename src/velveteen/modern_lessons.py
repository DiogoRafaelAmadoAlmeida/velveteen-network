"""Dated contemporary questions and answers for offline learning.

The original lesson text is dedicated to CC0-1.0. Bibliographic references
identify the factual sources, whose own text, images and other materials
remain subject to their respective terms. No web pages are bundled or read.

To refresh, verify new facts against primary sources, date each question,
keep review topics separate, then update SNAPSHOT_DATE and the test pin.
Study cursors wrap at TRAIN_COUNT. Review occupies [TRAIN_COUNT, COUNT).
"""

from urllib.parse import urlunsplit


DOMAINS = ("contemporary",)
SNAPSHOT_DATE = "2026-12-31"
LICENSE = "CC0-1.0"


def _collection(host, path, *lessons):
    """Keep the citation attached to each item when mixing subjects."""
    citation = urlunsplit(("https", host, path, "", ""))
    return tuple((citation, text) for text in lessons)


def _interleave(*collections):
    return tuple(item for group in zip(*collections, strict=True) for item in group)


_STUDY = _interleave(
    _collection(
        "www.nasa.gov", "/blogs/missions/2026/04/11/artemis-ii-astronauts-back-in-houston-reunite-with-families/",
        "What did the four Artemis II astronauts do in April 2026? They flew around the Moon and returned to Earth.",
        "Who represented Canada on the 2026 Artemis II mission? Astronaut Jeremy Hansen.",
        "How far from Earth did the Artemis II crew travel in April 2026? Their maximum distance was 252,756 miles.",
        "Where did Artemis II splash down on April 10, 2026? In the Pacific Ocean off San Diego.",
    ),
    _collection(
        "www.unicode.org", "/versions/Unicode17.0.0/",
        "Which version of the Unicode text standard appeared on September 9, 2025? Unicode 17.0.",
        "How many characters did Unicode 17.0 add in 2025? It added 4,803, bringing the count to 159,801.",
        "How many writing systems joined Unicode in its 2025 release? Four scripts gained support.",
        "Which scripts did Unicode 17.0 introduce in 2025? Sidetic, Tolong Siki, Beria Erfe and Tai Yo.",
    ),
    _collection(
        "wmo.int", "/publication-series/state-of-global-climate/state-of-global-climate-2025",
        "How warm was 2025 globally? The World Meteorological Organization put it about 1.43 °C above the 1850–1900 mean.",
        "How did 2025 rank for global heat in the WMO report? It ranked second or third, depending on the dataset.",
        "Which span accounted for all eleven warmest years in the WMO climate record through 2025? The years 2015–2025.",
        "What did the 2025 WMO climate report say about the ocean? It continued to warm and absorb carbon dioxide.",
    ),
    _collection(
        "www.lta.gov.sg", "/content/ltagov/en/upcoming_projects/rail_expansion/circle_line_6.html",
        "When did Singapore open the last section of its Circle Line to passengers? On July 12, 2026.",
        "What gap did Singapore's 2026 Circle Line extension close? It linked HarbourFront with Marina Bay.",
        "Which new stations closed Singapore's rail loop in 2026? Keppel, Cantonment and Prince Edward Road.",
        "How many stations did Singapore's Circle Line have after the 2026 extension? It had 33, including 12 interchanges.",
    ),
    _collection(
        "www.nobelprize.org", "/uploads/2025/10/press-chemistryprize2025.pdf",
        "Which materials earned the 2025 Nobel Prize in Chemistry? Porous crystals called metal-organic frameworks, or MOFs.",
        "Who shared the 2025 chemistry Nobel? Susumu Kitagawa, Richard Robson and Omar Yaghi.",
        "What links the metal ions in the frameworks honored by the 2025 chemistry Nobel? Long organic molecules.",
        "How can the materials behind the 2025 chemistry Nobel collect water? Some trap water molecules from dry air in their pores.",
    ),
    _collection(
        "www.unesco.org", "/en/articles/documentary-heritage-74-new-entries-unescos-memory-world-register",
        "What kinds of documents did UNESCO's Memory of the World register cover in 2025? It included maps, manuscripts and photographs.",
        "How many collections joined UNESCO's Memory of the World in April 2025? UNESCO added 74, raising the total to 570.",
        "Which 2025 UNESCO archive entry includes early X-ray photographs? The papers of Wilhelm Conrad Roentgen.",
        "Whose literary papers did New Zealand add to UNESCO's documentary register in 2025? Those of writer Katherine Mansfield.",
    ),
    _collection(
        "www.itu.int", "/en/mediacentre/Pages/PR-2025-11-17-Facts-and-Figures.aspx",
        "How many people used the internet in 2025? The ITU estimated about six billion users worldwide.",
        "How many people were still offline in 2025? The International Telecommunication Union estimated 2.2 billion.",
        "How much of the world's population lived within 5G coverage in 2025? The ITU estimated 55 percent.",
        "What share of mobile broadband subscriptions used 5G in 2025? The ITU put it at about one in three.",
    ),
    _collection(
        "www.kew.org", "/read-and-watch/top-10-species-2025",
        "Where did botanists find the orchid Telipogon cruentilabrum described in 2025? In the Andes of Ecuador.",
        "What makes the orchid Telipogon cruentilabrum, described in 2025, an epiphyte? It grows on tree daisies for support.",
        "Which flower did Kew's 2025 list of discoveries report from North Macedonia and Kosovo? A new species of snowdrop.",
        "What did Kew's 2025 roundup report from Indonesian New Guinea and Maluku? Botanists described six new orchid species.",
    ),
    _collection(
        "www.irena.org", "/-/media/Files/IRENA/Agency/Publication/2026/Mar/IRENA_DAT_RE_capacity_highlights_2026.pdf",
        "How much renewable power capacity existed worldwide at the end of 2025? IRENA reported 5,149 gigawatts.",
        "Which renewable source had the most installed capacity in 2025? Solar power led globally at 2,392 gigawatts.",
        "How much did worldwide renewable power capacity grow in 2025? IRENA measured an increase of 692 gigawatts, or 15.5 percent.",
        "How did solar and wind additions compare in 2025? Worldwide solar capacity grew by 511 gigawatts and wind by 159.",
    ),
    _collection(
        "www.nsf.gov", "/news/first-imagery-nsf-doe-vera-c-rubin-observatory",
        "Where is the Vera C. Rubin Observatory that released its first images in June 2025? On Cerro Pachón in Chile.",
        "Why did NSF highlight Cerro Pachón in its 2025 account of Rubin Observatory? Dry air and dark skies aid observation.",
        "How large is the telescope behind Rubin Observatory's 2025 images? Its diameter is 8.4 metres.",
        "What did about ten hours of Rubin test observations reveal in 2025? Astronomers found 2,104 new asteroids, including seven near Earth.",
    ),
    _collection(
        "www.python.org", "/downloads/release/python-3140/",
        "What are t-strings in Python 3.14, released in 2025? They are template strings for custom text processing.",
        "Which compression format did Python 3.14 add to its library in 2025? The compression.zstd module handles Zstandard data.",
        "When does Python 3.14 evaluate annotations by default? The 2025 release defers evaluation until the annotations are needed.",
        "What new option for running Python code gained official support in version 3.14 in 2025? Free-threaded Python.",
    ),
    _collection(
        "www.un.org", "/en/desa/latest-urbanization-data-reveal-world%E2%80%99s-most-populous-cities",
        "What fraction of humanity lived in cities in the UN's 2025 study? It put the share at 45 percent, counting towns separately.",
        "How did the UN define a megacity in 2025? An urban area with at least ten million residents.",
        "How many megacities did the UN count in 2025? There were 33 worldwide, including 19 in Asia.",
        "Which city led the UN's 2025 population estimates? Jakarta in Indonesia, with nearly 42 million people.",
    ),
    _collection(
        "www.nasa.gov", "/news-release/nasa-isro-satellite-lifts-off-to-track-earths-changing-surfaces/",
        "Who built the NISAR satellite launched in July 2025? NASA and India's space agency ISRO developed it together.",
        "Where did the NISAR spacecraft lift off on July 30, 2025? From the Satish Dhawan Space Centre in India.",
        "What does the radar on the 2025 NISAR mission track? It can detect movements of land and ice as small as a centimetre.",
        "What does the SAR in the 2025 satellite name NISAR mean? It stands for synthetic aperture radar.",
    ),
    _collection(
        "www.expo2025.or.jp", "/en/expo-map-index/main-facilities/grandring/",
        "What was the Grand Ring at Expo 2025 in Osaka? A circular wooden structure at the Yumeshima site.",
        "How did builders connect timbers in Osaka's 2025 Grand Ring? They used traditional Japanese nuki joints alongside modern methods.",
        "How wide was the Grand Ring at Expo 2025 in Japan? About 30 metres, with an outer diameter of roughly 675 metres.",
        "Which types of wood went into Osaka's Grand Ring for Expo 2025? Japanese cedar, Japanese cypress and Scots pine.",
    ),
    _collection(
        "seabed2030.org",
        "/2026/04/20/global-seabed-mapping-reaches-new-milestone-as-five-million-square-kilometres-added-in-a-year/",
        "What share of the ocean floor had Seabed 2030 reported as mapped by April 2026? The project put it at 28.7 percent.",
        "What area did Seabed 2030's April 2026 map cover? Roughly 104 million square kilometres of seafloor.",
        "How much seafloor mapping did Seabed 2030 add in the year to April 2026? Nearly five million square kilometres.",
        "Where does Seabed 2030 share its 2026 mapping results? The project contributes data to the freely available GEBCO Ocean Map.",
    ),
    _collection(
        "www.fz-juelich.de", "/en/news/archive/press-release/2025/europes-first-supercomputer-reaches-1-exaflop-s",
        "Which supercomputer first reached exascale in Europe in 2025? JUPITER at the Jülich research centre.",
        "What did JUPITER's 2025 exascale result mean? It performed about a billion billion floating-point operations per second.",
        "What test measured JUPITER's 2025 exascale performance? The Linpack benchmark using 64-bit arithmetic.",
        "Where did JUPITER place on the November 2025 TOP500 list of supercomputers? It ranked fourth worldwide.",
    ),
    _collection(
        "www.fao.org", "/newsroom/detail/global-deforestation-slows--but-forests-remain-under-pressure--fao-report-shows/en",
        "How much land did forests cover in FAO's 2025 assessment? About 4.14 billion hectares, or 32 percent of the world's land area.",
        "Where were nearly half of the world's forests in 2025? FAO placed them in the tropics.",
        "What share of the world's forests regenerated naturally in the 2025 FAO assessment? Around 92 percent by area.",
        "What was the annual net loss of forest from 2015 to 2025? FAO estimated 4.12 million hectares a year after accounting for gains.",
    ),
    _collection(
        "newsroom.loc.gov",
        "/news/national-recording-registry-inducts-sounds-of-elton-john--chicago--broadway-s--hamilton---mary-j.-bl"
        "/s/986b2312-27dd-4b66-bd41-3113e0cb2e57",
        "Who chose the 2025 additions to the US National Recording Registry? Librarian of Congress Carla Hayden selected 25 recordings.",
        "How many titles did the US National Recording Registry contain after the 2025 selections? The total reached 675.",
        "Which Miles Davis album joined the US National Recording Registry in 2025? His jazz fusion album Bitches Brew.",
        "Which Mexican singer's recording of El Rey entered the US National Recording Registry in 2025? Vicente Fernández.",
    ),
)

_REVIEW = (
    *_collection(
        "www.worldathletics.org", "/en/news/ratified-world-records-duplantis-troscianka-yan-zhang",
        "How high did Mondo Duplantis vault in Tokyo in September 2025? He cleared 6.30 metres for a world record.",
        "Which event earned Zhang Jiale an under-20 world record in August 2025? The hammer throw, at 77.24 metres.",
        "How far did Yan Ziyi throw the javelin for an under-20 world record in 2025? She threw it 65.89 metres.",
        "Who scored 8,514 points in the under-20 decathlon at Tampere in 2025? Hubert Troscianka of Poland.",
    ),
    *_collection(
        "www.nist.gov", "/news-events/news/2025/07/nist-ion-clock-sets-new-record-most-accurate-clock-world",
        "What keeps time in the optical clock announced by NIST in July 2025? A single trapped aluminum ion.",
        "How did NIST cool the aluminum ion in its 2025 clock? It paired the ion with a magnesium ion that lasers can cool.",
        "How did researchers read the NIST quantum logic clock in 2025? They measured the motion of the magnesium ion.",
        "What disturbed the ticking of NIST's ion clock before its 2025 upgrade? Stray electric fields caused tiny unwanted movements.",
    ),
)

_ITEMS = _STUDY + _REVIEW
TRAIN_COUNT = len(_STUDY)
HOLDOUT_COUNT = len(_REVIEW)
COUNT = len(_ITEMS)
SOURCES = tuple(dict.fromkeys(url for url, _ in _ITEMS))


def _item(index: int) -> tuple[str, str]:
    if type(index) is not int or index < 0:
        raise ValueError("invalid lesson index")
    return _ITEMS[index % COUNT]


def lesson(domain: str, index: int) -> str:
    """Read a dated question and its answer from the pinned snapshot."""
    if domain not in DOMAINS:
        raise ValueError("invalid lesson domain")
    return _item(index)[1]


def source_url(index: int) -> str:
    """Return the primary reference without opening a connection."""
    return _item(index)[0]

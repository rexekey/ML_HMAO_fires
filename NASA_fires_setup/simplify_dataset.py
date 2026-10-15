import pandas as pd

RAW_ARCHIVE_CSV = "fires_proceed_data/fire_archive_hmao_exact.csv"
RAW_NRT_CSV     = "fires_proceed_data/fire_nrt_hmao_exact.csv"

OUT_ARCHIVE_CSV = "fires_proceed_data/fire_archive_simple.csv"
OUT_NRT_CSV     = "fires_proceed_data/fire_nrt_simple.csv"


def simplify_archive():
    df = pd.read_csv(RAW_ARCHIVE_CSV)  

    df_simple = df[[
        "latitude",
        "longitude",
        "acq_date",
        "confidence",
        "daynight"
    ]]

    df_simple.to_csv(OUT_ARCHIVE_CSV, index=False)
    print("Готово:", OUT_ARCHIVE_CSV)


def simplify_nrt():
    df = pd.read_csv(RAW_NRT_CSV) 
    df_simple = df[[
        "latitude",
        "longitude",
        "acq_date",
        "confidence",
        "daynight"
    ]]

    df_simple.to_csv(OUT_NRT_CSV, index=False)
    print("Готово:", OUT_NRT_CSV)



simplify_archive()
simplify_nrt()


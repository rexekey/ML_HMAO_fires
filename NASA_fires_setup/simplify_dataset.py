import pandas as pd

RAW_ARCHIVE_CSV = "fires_proceed_data/fire_archive_hmao_exact.csv"
RAW_NRT_CSV     = "fires_proceed_data/fire_nrt_hmao_exact.csv"

OUT_ARCHIVE_CSV = "fires_proceed_data/fire_archive_simple.csv"
OUT_NRT_CSV     = "fires_proceed_data/fire_nrt_simple.csv"


def simplify_archive():
    df = pd.read_csv(RAW_ARCHIVE_CSV)  # у архивного файла такие же колонки: latitude, longitude, acq_date и т.д. [file:12]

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
    df = pd.read_csv(RAW_NRT_CSV)  # NRT тот же формат колонок, что и archive [file:12]

    df_simple = df[[
        "latitude",
        "longitude",
        "acq_date",
        "confidence",
        "daynight"
    ]]

    df_simple.to_csv(OUT_NRT_CSV, index=False)
    print("Готово:", OUT_NRT_CSV)


def main():
    simplify_archive()
    simplify_nrt()


if __name__ == "__main__":
    main()

import os
import logging
import pandas as pd

# Configure module-level logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)


class AnimeDataLoader:
    """
    Loads, validates, and preprocesses the anime CSV dataset.

    Args:
        original_csv (str): Path to the raw input CSV file.
        processed_csv (str): Path where the processed CSV will be saved.
    """

    REQUIRED_COLUMNS = {"Name", "Genres", "sypnopsis"}

    def __init__(self, original_csv: str, processed_csv: str):
        self.original_csv = original_csv
        self.processed_csv = processed_csv

    def _validate_file(self) -> None:
        """Check that the source CSV file exists."""
        if not os.path.exists(self.original_csv):
            raise FileNotFoundError(
                f"Source CSV file not found: '{self.original_csv}'"
            )

    def _validate_columns(self, df: pd.DataFrame) -> None:
        """Ensure all required columns are present in the DataFrame."""
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Missing required column(s) in CSV: {missing}. "
                f"Found columns: {list(df.columns)}"
            )

    def _build_combined_info(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create a single text field combining title, synopsis, and genres."""
        df = df.copy()
        df["combined_info"] = (
            "Title: " + df["Name"].str.strip()
            + " | Overview: " + df["sypnopsis"].str.strip()
            + " | Genres: " + df["Genres"].str.strip()
        )
        return df

    def load_and_process(self) -> tuple[str, pd.DataFrame]:
        """
        Full pipeline: load → validate → clean → combine → save.

        Returns:
            tuple: (path to processed CSV, processed DataFrame)
        """
        # Step 1: Validate file path
        self._validate_file()
        logger.info(f"Loading CSV from: {self.original_csv}")

        # Step 2: Load CSV, skip bad lines, drop rows with any NaN
        df = pd.read_csv(
            self.original_csv,
            encoding="utf-8",
            on_bad_lines="skip"
        )
        logger.info(f"Loaded {len(df)} rows before cleaning.")

        # Step 3: Strip whitespace from column names (handles hidden spaces)
        df.columns = df.columns.str.strip()

        # Step 4: Validate required columns exist
        self._validate_columns(df)

        # Step 5: Drop rows where required columns are NaN
        df = df.dropna(subset=list(self.REQUIRED_COLUMNS))
        logger.info(f"{len(df)} rows remaining after dropping NaN values.")

        # Step 6: Build the combined text info column
        df = self._build_combined_info(df)

        # Step 7: Ensure output directory exists
        output_dir = os.path.dirname(self.processed_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Step 8: Save processed data
        df[["combined_info"]].to_csv(
            self.processed_csv, index=False, encoding="utf-8"
        )
        logger.info(f"Processed CSV saved to: {self.processed_csv}")

        return self.processed_csv, df
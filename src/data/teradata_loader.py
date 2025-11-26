import pandas as pd
import numpy as np
import warnings
from omegaconf import DictConfig
import logging

logger = logging.getLogger(__name__)

class TeradataLoader:
    """Data loader for fetching and preprocessing data from Teradata.

    Handles connection management, SQL query execution, and basic feature engineering.
    """

    def __init__(self, cfg: DictConfig):
        """Initialize the loader with configuration.

        Args:
            cfg: Hydra/OmegaConf configuration containing Teradata connection info and chunk size.
        """
        self.cfg = cfg
        self.conn = None  # teradatasql DBAPI connection

    def connect(self):
        """Establish a connection to Teradata using the teradatasql driver."""
        try:
            import teradatasql
            self.conn = teradatasql.connect(
                host=self.cfg.teradata.host,
                user=self.cfg.teradata.username,
                password=self.cfg.teradata.password,
                database=self.cfg.teradata.database,
            )
            logger.info(f"Connected to Teradata at {self.cfg.teradata.host}")
        except ImportError:
            logger.error("Package 'teradatasql' not installed. Install with 'pip install teradatasql'.")
            raise
        except Exception as e:
            logger.error(f"Failed to connect to Teradata: {e}")
            raise

    def fetch_data(self):
        """Fetch customer, offer, and issuance data from Teradata.

        Returns:
            tuple: (customer_df, offer_df, issuance_iter) where issuance_iter is a pandas iterator of chunks.
        """
        # Suppress pandas warning about non‑SQLAlchemy connections
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message="pandas only supports SQLAlchemy connectable*",
        )
        logger.info("Fetching data from Teradata...")
        try:
            # Customer profile
            logger.info("Fetching Customer Data...")
            query_cust = "SELECT * FROM DEV_DIWAKAR.CUSTOMER"
            customer_df = pd.read_sql(query_cust, self.conn)

            # Offer pool
            logger.info("Fetching Offer Pool...")
            query_offer = "SELECT * FROM DEV_DIWAKAR.OFFER_POOL"
            offer_df = pd.read_sql(query_offer, self.conn)

            # Issuance history (chunked)
            logger.info(f"Fetching Interaction History in chunks of {self.cfg.teradata.chunk_size}...")
            query_issuance = "SELECT * FROM DEV_DIWAKAR.CUSTOMER_OFFER_ISSUANCE"
            issuance_iter = pd.read_sql(
                query_issuance, self.conn, chunksize=self.cfg.teradata.chunk_size
            )

            logger.info(
                f"Data fetched successfully. Customers: {len(customer_df)}, Offers: {len(offer_df)}"
            )
            return customer_df, offer_df, issuance_iter
        except Exception as e:
            logger.error(f"Error fetching data from Teradata: {e}")
            raise

    def fetch_customers_only(self):
        """Fetch only customer data from Teradata for batch prediction.
        
        Returns:
            pd.DataFrame: Customer data
        """
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message="pandas only supports SQLAlchemy connectable*",
        )
        logger.info("Fetching customer data from Teradata...")
        try:
            query_cust = "SELECT * FROM DEV_DIWAKAR.CUSTOMER"
            customer_df = pd.read_sql(query_cust, self.conn)
            logger.info(f"Data fetched successfully. Customers: {len(customer_df)}")
            return customer_df
        except Exception as e:
            logger.error(f"Error fetching customer data from Teradata: {e}")
            raise

    def preprocess_customers_only(self, customer_df: pd.DataFrame):
        """Preprocess only customer data for batch prediction.
        
        Args:
            customer_df: Raw customer dataframe
            
        Returns:
            pd.DataFrame: Preprocessed customer dataframe
        """
        logger.info("Preprocessing customer data...")
        
        # Standardize column names to uppercase for consistency
        customer_df.columns = customer_df.columns.str.upper()

        # Drop non-numeric columns that aren't useful for RL (PII, but NOT IDs)
        cols_to_drop = ["FIRST_NAME", "LAST_NAME", "EMAIL_ADDR", "PHONE_NBR", "ADDRESS", "CITY", "STATE", "STATE_CD"]
        customer_df.drop(columns=[col for col in cols_to_drop if col in customer_df.columns], inplace=True)
        
        # Calculate AGE if missing
        if "AGE" not in customer_df.columns and "DATEOFBIRTH" in customer_df.columns:
            logger.info("Calculating AGE from DATEOFBIRTH...")
            customer_df["DATEOFBIRTH"] = pd.to_datetime(customer_df["DATEOFBIRTH"], errors="coerce")
            now = pd.Timestamp.now()
            customer_df["AGE"] = (now - customer_df["DATEOFBIRTH"]).dt.days / 365.25
            customer_df.drop(columns=["DATEOFBIRTH"], inplace=True)

        # Add dummy INCOME column if missing (to match training dimensions)
        if "INCOME" not in customer_df.columns:
            logger.info("INCOME column not found, adding dummy column with value 0")
            customer_df["INCOME"] = 0.0

        # Normalise numeric features
        if "AGE" in customer_df.columns:
            customer_df["AGE"] = (customer_df["AGE"] - customer_df["AGE"].mean()) / (customer_df["AGE"].std() + 1e-8)
        if "INCOME" in customer_df.columns:
            customer_df["INCOME"] = (customer_df["INCOME"] - customer_df["INCOME"].mean()) / (customer_df["INCOME"].std() + 1e-8)

        # One‑hot encode categorical features
        if "CUSTOMER_SEGMENT" in customer_df.columns:
            customer_df = pd.get_dummies(customer_df, columns=["CUSTOMER_SEGMENT"])
        
        # Convert boolean columns (from get_dummies) to integers
        bool_cols = customer_df.select_dtypes(include=['bool']).columns
        customer_df[bool_cols] = customer_df[bool_cols].astype(int)
        
        # Keep only numeric columns, but preserve ID columns even if they're strings
        id_cols = [col for col in customer_df.columns if 'ID' in col.upper() or col.upper() == 'CUST_ID' or col == 'Cust_Id']
        
        customer_df_numeric = customer_df.select_dtypes(include=[np.number])
        
        # Re-add ID columns
        for col in id_cols:
            if col in customer_df.columns and col not in customer_df_numeric.columns:
                customer_df_numeric[col] = customer_df[col]
        
        logger.info(f"Final customer features: {list(customer_df_numeric.columns)}")

        return customer_df_numeric


    def preprocess(self, customer_df: pd.DataFrame, offer_df: pd.DataFrame):
        """Preprocess raw data into features suitable for the RL agent.

        Steps:
            1. Ensure an AGE column exists (calculate from DateofBirth if needed).
            2. Z‑score normalise numeric columns (AGE, INCOME).
            3. One‑hot encode categorical columns (CUSTOMER_SEGMENT, CATEGORY).
        """
        logger.info("Preprocessing data...")
        
        # Standardize column names to uppercase for consistency
        customer_df.columns = customer_df.columns.str.upper()
        offer_df.columns = offer_df.columns.str.upper()

        # Drop non-numeric columns that aren't useful for RL (PII, but NOT IDs)
        cols_to_drop = ["FIRST_NAME", "LAST_NAME", "EMAIL_ADDR", "PHONE_NBR", "ADDRESS", "CITY", "STATE"]
        customer_df.drop(columns=[col for col in cols_to_drop if col in customer_df.columns], inplace=True)
        
        # Calculate AGE if missing
        if "AGE" not in customer_df.columns and "DATEOFBIRTH" in customer_df.columns:
            logger.info("Calculating AGE from DATEOFBIRTH...")
            customer_df["DATEOFBIRTH"] = pd.to_datetime(customer_df["DATEOFBIRTH"], errors="coerce")
            now = pd.Timestamp.now()
            customer_df["AGE"] = (now - customer_df["DATEOFBIRTH"]).dt.days / 365.25
            customer_df.drop(columns=["DATEOFBIRTH"], inplace=True)

        # Add dummy INCOME column if missing (to match training dimensions)
        if "INCOME" not in customer_df.columns:
            logger.info("INCOME column not found, adding dummy column with value 0")
            customer_df["INCOME"] = 0.0

        # Normalise numeric features
        if "AGE" in customer_df.columns:
            # Fill missing AGE
            if customer_df["AGE"].isnull().any():
                customer_df["AGE"].fillna(customer_df["AGE"].mean(), inplace=True)
                
            age_std = customer_df["AGE"].std()
            if age_std != 0:
                customer_df["AGE"] = (customer_df["AGE"] - customer_df["AGE"].mean()) / age_std
            else:
                customer_df["AGE"] = 0.0

        if "INCOME" in customer_df.columns:
            # Fill missing INCOME
            if customer_df["INCOME"].isnull().any():
                customer_df["INCOME"].fillna(customer_df["INCOME"].mean(), inplace=True)
            
            income_std = customer_df["INCOME"].std()
            if income_std != 0:
                customer_df["INCOME"] = (customer_df["INCOME"] - customer_df["INCOME"].mean()) / income_std
            else:
                customer_df["INCOME"] = 0.0

        # One‑hot encode categorical features
        if "CUSTOMER_SEGMENT" in customer_df.columns:
            customer_df = pd.get_dummies(customer_df, columns=["CUSTOMER_SEGMENT"])
        if "CATEGORY" in offer_df.columns:
            offer_df = pd.get_dummies(offer_df, columns=["CATEGORY"])
        
        # Convert boolean columns (from get_dummies) to integers
        bool_cols = customer_df.select_dtypes(include=['bool']).columns
        customer_df[bool_cols] = customer_df[bool_cols].astype(int)
        bool_cols_offer = offer_df.select_dtypes(include=['bool']).columns
        offer_df[bool_cols_offer] = offer_df[bool_cols_offer].astype(int)
        
        # Keep only numeric columns, but preserve ID columns even if they're strings
        id_cols = [col for col in customer_df.columns if 'ID' in col.upper() or col.upper() == 'CUST_ID' or col == 'Cust_Id']
        offer_id_cols = [col for col in offer_df.columns if 'ID' in col.upper()]
        
        customer_df_numeric = customer_df.select_dtypes(include=[np.number])
        offer_df_numeric = offer_df.select_dtypes(include=[np.number])
        
        # Re-add ID columns
        for col in id_cols:
            if col in customer_df.columns and col not in customer_df_numeric.columns:
                customer_df_numeric[col] = customer_df[col]
        for col in offer_id_cols:
            if col in offer_df.columns and col not in offer_df_numeric.columns:
                offer_df_numeric[col] = offer_df[col]
        
        logger.info(f"Final customer features: {list(customer_df_numeric.columns)}")

        return customer_df_numeric, offer_df_numeric

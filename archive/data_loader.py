"""
DataLoader: loads OFFER_POOL and CUSTOMER fully (small),
streams CUSTOMER_OFFER_ISSUANCE in chunks and yields merged chunks.
"""
from typing import Iterator
import pandas as pd
from dqn_offer_recommender.database_connector import TeradataConnector

class DataLoader:
    def __init__(self, connector: TeradataConnector, schema_prefix: str = "DEV_DIWAKAR"):
        self.conn = connector
        self.schema = schema_prefix

    def _find_column(self, df: pd.DataFrame, candidates):
        cols = {c.lower(): c for c in df.columns}
        for cand in candidates:
            if cand.lower() in cols:
                return cols[cand.lower()]
        return None

    def _rename_to_standard(self, df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
        # mapping: {standard_name: candidate_list}
        rename_map = {}
        for std, cands in mapping.items():
            col = self._find_column(df, cands)
            if col:
                rename_map[col] = std
        if rename_map:
            df = df.rename(columns=rename_map)
        return df

    def load_offers(self) -> pd.DataFrame:
        q = f"SELECT * FROM {self.schema}.OFFER_POOL"
        df = self.conn.fetch_dataframe(q)
        if df is None:
            return pd.DataFrame()
        # normalize Offer id and offer value column names
        df = self._rename_to_standard(df, {
            "Offer_Pool_id": ["Offer_Pool_Id", "Offer_Pool_id", "OFFER_POOL_ID", "Offer_PoolId", "offer_id"],
            "OFFER_VALUE": ["OFFER_VALUE", "Offer_Value", "offer_value", "OFFERVAL"],
            "OFFER_CATEGORY": ["OFFER_CATEGORY", "OFFER_CATEGORY", "offer_category", "CategoryNbr", "SubCategoryNbr"]
        })
        return df

    def load_customers(self) -> pd.DataFrame:
        q = f"SELECT * FROM {self.schema}.CUSTOMER"
        df = self.conn.fetch_dataframe(q)
        if df is None:
            return pd.DataFrame()
        # normalize customer id and common profile columns
        df = self._rename_to_standard(df, {
            "CUST_ID": ["CUST_ID", "Cust_Id", "cust_id", "customer_id", "Customer_ID"],
            "CUSTOMER_SEGMENT": ["CUSTOMER_SEGMENT", "customer_segment", "segment", "CUSTOMER_SEG"],
            "AGE": ["AGE", "age"],
            "INCOME_BRACKET": ["INCOME_BRACKET", "income_bracket", "income"],
            "HOUSEHOLD_SIZE": ["HOUSEHOLD_SIZE", "household_size", "HH_SIZE"]
        })
        return df

    def stream_issuance_merged(self, batch_size: int = 1000) -> Iterator[pd.DataFrame]:
        """
        Stream CUSTOMER_OFFER_ISSUANCE in chunks, normalize column names, and merge with customers+offers.
        Yields merged DataFrame chunks (columns normalized to include CUST_ID and Offer_Pool_id).
        """
        offers = self.load_offers()
        customers = self.load_customers()

        if offers is None or offers.shape[0] == 0:
            raise RuntimeError("Offers table is empty or failed to load.")
        if customers is None or customers.shape[0] == 0:
            raise RuntimeError("Customers table is empty or failed to load.")

        # ensure offers/customers have canonical id columns for merging
        if "Offer_Pool_id" not in offers.columns:
            # try additional variants just in case
            cand = self._find_column(offers, ["Offer_Pool_Id", "Offer_Pool_id", "offer_id", "OFFER_POOL_ID"])
            if cand:
                offers = offers.rename(columns={cand: "Offer_Pool_id"})
        if "CUST_ID" not in customers.columns:
            cand = self._find_column(customers, ["CUST_ID", "cust_id", "customer_id", "Cust_Id"])
            if cand:
                customers = customers.rename(columns={cand: "CUST_ID"})

        # stream issuance table (select * to preserve whatever names exist)
        q = f"SELECT * FROM {self.schema}.CUSTOMER_OFFER_ISSUANCE"
        for chunk in self.conn.fetch_in_chunks(q, batch_size=batch_size):
            if chunk is None or chunk.shape[0] == 0:
                continue
            # normalize chunk id columns to canonical names
            # find cust id in chunk
            if "CUST_ID" not in chunk.columns:
                cust_col = self._find_column(chunk, ["CUST_ID", "cust_id", "Cust_Id", "customer_id"])
                if cust_col:
                    chunk = chunk.rename(columns={cust_col: "CUST_ID"})
            # find offer id in chunk
            if "Offer_Pool_id" not in chunk.columns:
                offer_col = self._find_column(chunk, ["Offer_Pool_Id", "Offer_Pool_id", "Offer_PoolId", "offer_id"])
                if offer_col:
                    chunk = chunk.rename(columns={offer_col: "Offer_Pool_id"})

            # If still missing critical columns, raise informative error
            if "CUST_ID" not in chunk.columns:
                raise KeyError("Issuance chunk missing customer id column. Available: " + ", ".join(chunk.columns))
            if "Offer_Pool_id" not in chunk.columns:
                raise KeyError("Issuance chunk missing offer id column. Available: " + ", ".join(chunk.columns))

            # perform left merge using canonical column names
            merged = chunk.merge(customers, how="left", on="CUST_ID")
            merged = merged.merge(offers, how="left", on="Offer_Pool_id")
            yield merged
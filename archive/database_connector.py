"""
TeradataConnector: connect, fetch full DataFrame or stream query results in chunks.
Requires teradatasql and pandas.
"""
from typing import Optional, Iterator, Tuple, Any
import pandas as pd

class TeradataConnector:
    def __init__(self, host: str, user: str, password: str, port: Optional[int] = None, timeout: Optional[int] = None):
        self.host = host
        self.user = user
        self.password = password
        self.port = port
        self.timeout = timeout
        self._conn = None

    def _host_arg(self) -> str:
        return f"{self.host}:{self.port}" if self.port else self.host

    def connect(self):
        if self._conn is not None:
            return self._conn
        try:
            import teradatasql
        except Exception as e:
            raise ImportError("teradatasql driver required: pip install teradatasql") from e
        host_arg = self._host_arg()
        conn_kwargs = {"host": host_arg, "user": self.user, "password": self.password}
        if self.timeout is not None:
            conn_kwargs["timeout"] = self.timeout
        self._conn = teradatasql.connect(**conn_kwargs)
        return self._conn

    def disconnect(self):
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
        return True

    def fetch_dataframe(self, query: str, params: Optional[Tuple[Any, ...]] = None) -> pd.DataFrame:
        conn = self._conn or self.connect()
        df = pd.read_sql_query(sql=query, con=conn, params=params)
        return df

    def fetch_in_chunks(self, query: str, batch_size: int = 1000, params: Optional[Tuple[Any, ...]] = None) -> Iterator[pd.DataFrame]:
        """
        Stream query results using server cursor and fetchmany. Yields pandas DataFrames.
        Caller should call disconnect() when finished.
        """
        conn = self._conn or self.connect()
        cur = None
        try:
            cur = conn.cursor()
            if params:
                cur.execute(query, params)
            else:
                cur.execute(query)
            cols = [d[0] for d in cur.description] if cur.description else []
            while True:
                rows = cur.fetchmany(batch_size)
                if not rows:
                    break
                yield pd.DataFrame(rows, columns=cols)
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
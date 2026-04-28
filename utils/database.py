import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
from enum import Enum


class ProcessingMethod(Enum):
    DnCNN = "dncnn"
    GAUSSIAN = "gaussian"
    MEDIAN = "median"
    BILATERAL = "bilateral"
    NLM = "non_local_means"


@dataclass
class ProcessingRecord:
    id: Optional[int]
    input_path: str
    output_path: Optional[str]
    comparison_path: Optional[str]
    method: str
    parameters: Dict[str, Any]
    input_shape: tuple
    output_shape: tuple
    processing_time: float
    created_at: str
    notes: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['parameters'] = json.dumps(self.parameters)
        result['input_shape'] = json.dumps(self.input_shape)
        result['output_shape'] = json.dumps(self.output_shape)
        return result
    
    @classmethod
    def from_row(cls, row: tuple, columns: List[str]) -> 'ProcessingRecord':
        data = dict(zip(columns, row))
        
        if 'parameters' in data and isinstance(data['parameters'], str):
            data['parameters'] = json.loads(data['parameters'])
        if 'input_shape' in data and isinstance(data['input_shape'], str):
            data['input_shape'] = tuple(json.loads(data['input_shape']))
        if 'output_shape' in data and isinstance(data['output_shape'], str):
            data['output_shape'] = tuple(json.loads(data['output_shape']))
        
        return cls(**data)


class DatabaseManager:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_db(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS processing_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_path TEXT NOT NULL,
                output_path TEXT,
                comparison_path TEXT,
                method TEXT NOT NULL,
                parameters TEXT NOT NULL,
                input_shape TEXT NOT NULL,
                output_shape TEXT NOT NULL,
                processing_time REAL NOT NULL,
                created_at TEXT NOT NULL,
                notes TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_method ON processing_records(method)
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_created_at ON processing_records(created_at)
        ''')
        
        conn.commit()
        conn.close()
    
    def add_record(
        self,
        input_path: str,
        method: str,
        parameters: Dict[str, Any],
        input_shape: tuple,
        output_shape: tuple,
        processing_time: float,
        output_path: Optional[str] = None,
        comparison_path: Optional[str] = None,
        notes: Optional[str] = None
    ) -> int:
        record = ProcessingRecord(
            id=None,
            input_path=input_path,
            output_path=output_path,
            comparison_path=comparison_path,
            method=method,
            parameters=parameters,
            input_shape=input_shape,
            output_shape=output_shape,
            processing_time=processing_time,
            created_at=datetime.now().isoformat(),
            notes=notes
        )
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO processing_records 
            (input_path, output_path, comparison_path, method, parameters, 
             input_shape, output_shape, processing_time, created_at, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            record.input_path,
            record.output_path,
            record.comparison_path,
            record.method,
            json.dumps(record.parameters),
            json.dumps(record.input_shape),
            json.dumps(record.output_shape),
            record.processing_time,
            record.created_at,
            record.notes
        ))
        
        record_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return record_id
    
    def get_record(self, record_id: int) -> Optional[ProcessingRecord]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM processing_records WHERE id = ?', (record_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row is None:
            return None
        
        columns = [desc[0] for desc in cursor.description]
        return ProcessingRecord.from_row(tuple(row), columns)
    
    def get_all_records(
        self,
        limit: int = 100,
        offset: int = 0,
        method: Optional[str] = None
    ) -> List[ProcessingRecord]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        if method:
            cursor.execute('''
                SELECT * FROM processing_records 
                WHERE method = ? 
                ORDER BY created_at DESC 
                LIMIT ? OFFSET ?
            ''', (method, limit, offset))
        else:
            cursor.execute('''
                SELECT * FROM processing_records 
                ORDER BY created_at DESC 
                LIMIT ? OFFSET ?
            ''', (limit, offset))
        
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        
        return [ProcessingRecord.from_row(tuple(row), columns) for row in rows]
    
    def get_records_by_method(self, method: str, limit: int = 100) -> List[ProcessingRecord]:
        return self.get_all_records(limit=limit, method=method)
    
    def search_records(
        self,
        keyword: str,
        limit: int = 100
    ) -> List[ProcessingRecord]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        search_pattern = f'%{keyword}%'
        cursor.execute('''
            SELECT * FROM processing_records 
            WHERE input_path LIKE ? OR notes LIKE ? OR method LIKE ?
            ORDER BY created_at DESC 
            LIMIT ?
        ''', (search_pattern, search_pattern, search_pattern, limit))
        
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        
        return [ProcessingRecord.from_row(tuple(row), columns) for row in rows]
    
    def update_record_notes(self, record_id: int, notes: str) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE processing_records 
            SET notes = ? 
            WHERE id = ?
        ''', (notes, record_id))
        
        updated = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return updated
    
    def delete_record(self, record_id: int) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM processing_records WHERE id = ?', (record_id,))
        
        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return deleted
    
    def get_statistics(self) -> Dict[str, Any]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM processing_records')
        total_count = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT method, COUNT(*), AVG(processing_time)
            FROM processing_records 
            GROUP BY method
        ''')
        method_stats = cursor.fetchall()
        
        cursor.execute('''
            SELECT AVG(processing_time) FROM processing_records
        ''')
        avg_time = cursor.fetchone()[0] or 0
        
        conn.close()
        
        return {
            'total_records': total_count,
            'average_processing_time': avg_time,
            'method_breakdown': [
                {
                    'method': row[0],
                    'count': row[1],
                    'avg_time': row[2]
                }
                for row in method_stats
            ]
        }
    
    def get_latest_record(self) -> Optional[ProcessingRecord]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM processing_records 
            ORDER BY created_at DESC 
            LIMIT 1
        ''')
        row = cursor.fetchone()
        
        conn.close()
        
        if row is None:
            return None
        
        columns = [desc[0] for desc in cursor.description]
        return ProcessingRecord.from_row(tuple(row), columns)

"""Phase 3 executable utility tools and their isolated registry."""

import ast
import csv
import json
import math
import operator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, parse, request
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, field_validator

from app.schemas.common import ForgeModel
from app.tools.base import Tool
from app.tools.registry import ToolRegistry


class CSVLookupInput(ForgeModel):
    filename: str = Field(min_length=1)
    column: str = Field(min_length=1)
    value: str = Field(min_length=1)


class CSVLookupOutput(ForgeModel):
    filename: str
    matches: list[dict[str, str]]
    source_references: list[dict[str, str | int]]


class CalculatorInput(ForgeModel):
    expression: str = Field(min_length=1, max_length=200)


class CalculatorOutput(ForgeModel):
    result: str


class CurrentDateInput(ForgeModel):
    pass


class CurrentDateOutput(ForgeModel):
    current_datetime: datetime


class OpenMeteoInput(ForgeModel):
    latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)
    longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)
    forecast_days: int = Field(default=1, ge=1, le=7, strict=True)


class OpenMeteoOutput(ForgeModel):
    model_config = ConfigDict(extra="allow")
    current: dict[str, Any]


class CSVLookupTool(Tool):
    name = "csv_lookup"
    description = "Find CSV rows by an exact column name and case-insensitive value substring."
    input_model = CSVLookupInput
    output_model = CSVLookupOutput
    timeout_seconds = 3.0
    max_source_bytes = 10_000_000
    max_rows = 10_000

    def __init__(self, csv_files: dict[str, Path] | None = None) -> None:
        self.csv_files = {
            name: Path(path).resolve()
            for name, path in (csv_files or {}).items()
        }

    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Ingested CSV filename."},
                "column": {"type": "string", "description": "Exact CSV column heading."},
                "value": {"type": "string", "description": "Value substring to find."},
            },
            "required": ["filename", "column", "value"],
            "additionalProperties": False,
        }

    def run(self, arguments: dict[str, Any]) -> str:
        parsed = self.input_model.model_validate(arguments)
        filename, column, value = parsed.filename, parsed.column, parsed.value
        path = self.csv_files.get(filename)
        if path is None:
            raise ValueError(f"CSV file is not approved: {filename}")
        if not path.is_file():
            raise FileNotFoundError(f"Authorized CSV source is unavailable: {filename}")
        if path.stat().st_size > self.max_source_bytes:
            raise ValueError(f"CSV exceeds the {self.max_source_bytes}-byte limit.")
        matches: list[dict[str, str]] = []
        source_references: list[dict[str, str | int]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if column not in (reader.fieldnames or []):
                raise ValueError(f"CSV column not found: {column}")
            for row_number, row in enumerate(reader, start=2):
                if row_number > self.max_rows + 1:
                    raise ValueError(f"CSV exceeds the {self.max_rows}-row limit.")
                if value.casefold() in (row.get(column) or "").casefold():
                    matches.append({key: item or "" for key, item in row.items() if key})
                    source_references.append(
                        {"filename": filename, "csv_row": row_number}
                    )
                    if len(matches) >= 20:
                        break
        return json.dumps(
            {
                "filename": filename,
                "matches": matches,
                "source_references": source_references,
            },
            ensure_ascii=False,
        )


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate bounded arithmetic expressions without executing Python code."
    input_model = CalculatorInput
    output_model = CalculatorOutput
    timeout_seconds = 1.0
    max_ast_nodes = 64

    _binary_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    _unary_operators = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"expression": {"type": "string", "maxLength": 200}},
            "required": ["expression"],
            "additionalProperties": False,
        }

    def run(self, arguments: dict[str, Any]) -> str:
        parsed = self.input_model.model_validate(arguments)
        expression = parsed.expression
        if not expression.strip() or len(expression) > 200:
            raise ValueError("Expression must contain between 1 and 200 characters.")
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid arithmetic expression: {exc.msg}") from exc
        if sum(1 for _ in ast.walk(tree)) > self.max_ast_nodes:
            raise ValueError("Arithmetic expression exceeds the operation limit.")

        def evaluate(node: ast.AST) -> int | float:
            if isinstance(node, ast.Expression):
                return evaluate(node.body)
            if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
                result: int | float = node.value
            elif isinstance(node, ast.BinOp) and type(node.op) in self._binary_operators:
                left = evaluate(node.left)
                right = evaluate(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 100:
                    raise ValueError("Exponent magnitude cannot exceed 100.")
                result = self._binary_operators[type(node.op)](left, right)
            elif isinstance(node, ast.UnaryOp) and type(node.op) in self._unary_operators:
                result = self._unary_operators[type(node.op)](evaluate(node.operand))
            else:
                raise ValueError("Only numeric literals and basic arithmetic are allowed.")
            try:
                finite_result = math.isfinite(float(result))
            except OverflowError as exc:
                raise ValueError("Arithmetic result is outside the supported numeric range.") from exc
            if not finite_result or abs(result) > 1e100:
                raise ValueError("Arithmetic result is outside the supported numeric range.")
            return result

        return str(evaluate(tree))


class CurrentDateTool(Tool):
    name = "current_date"
    description = "Return the current UTC date and time from the system clock."
    input_model = CurrentDateInput
    output_model = CurrentDateOutput
    timeout_seconds = 1.0

    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    def run(self, arguments: dict[str, Any]) -> str:
        self.input_model.model_validate(arguments)
        return json.dumps(
            {"current_datetime": datetime.now(timezone.utc).isoformat()}
        )


class OpenMeteoTool(Tool):
    name = "open_meteo"
    description = "Fetch current conditions and a short forecast from the keyless Open-Meteo API; requires internet access."
    input_model = OpenMeteoInput
    output_model = OpenMeteoOutput
    timeout_seconds = 8.0

    def __init__(self, timeout: float = 8.0) -> None:
        if timeout <= 0:
            raise ValueError("Open-Meteo timeout must be greater than zero.")
        self.timeout = timeout

    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "latitude": {"type": "number", "minimum": -90, "maximum": 90},
                "longitude": {"type": "number", "minimum": -180, "maximum": 180},
                "forecast_days": {"type": "integer", "minimum": 1, "maximum": 7},
            },
            "required": ["latitude", "longitude"],
            "additionalProperties": False,
        }

    def run(self, arguments: dict[str, Any]) -> str:
        parsed = self.input_model.model_validate(arguments)
        latitude, longitude = parsed.latitude, parsed.longitude
        forecast_days = parsed.forecast_days
        query = parse.urlencode(
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": forecast_days,
                "timezone": "UTC",
            }
        )
        endpoint = f"https://api.open-meteo.com/v1/forecast?{query}"
        parsed_endpoint = urlsplit(endpoint)
        if (
            parsed_endpoint.scheme != "https"
            or parsed_endpoint.hostname != "api.open-meteo.com"
            or parsed_endpoint.path != "/v1/forecast"
        ):
            raise ValueError("Weather requests are restricted to the Open-Meteo forecast endpoint.")
        try:
            opener = request.build_opener(_RejectRedirects())
            with opener.open(endpoint, timeout=self.timeout) as response:
                raw = response.read(1_000_001)
        except (error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Open-Meteo request failed: {exc}") from exc
        if len(raw) > 1_000_000:
            raise RuntimeError("Open-Meteo response exceeded the 1 MB safety limit.")
        result = json.loads(raw.decode("utf-8"))
        result = self.output_model.model_validate(result)
        return json.dumps(result.model_dump(mode="json"), ensure_ascii=False)


class _RejectRedirects(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise error.HTTPError(req.full_url, code, "Redirect denied", headers, fp)


def build_phase3_registry(
    csv_files: dict[str, Path] | None = None,
    *,
    weather_timeout: float = 8.0,
) -> ToolRegistry:
    """Return a Phase 3 registry without changing Phase 1's empty default registry."""

    registry = ToolRegistry()
    for tool in (
        CSVLookupTool(csv_files),
        CalculatorTool(),
        CurrentDateTool(),
        OpenMeteoTool(timeout=weather_timeout),
    ):
        registry.register(tool)
    return registry

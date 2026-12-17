"""Sphinx directives that document a benchopt benchmark from its code.

Nothing here is specific to TSRadar: the directives only rely on the layout
of a benchopt benchmark (``objective.py``, ``datasets/``, ``solvers/``).

- ``.. benchopt-interface::`` renders the data flow between the dataset, the
  objective and the solvers, from the signatures and docstrings of
  ``Objective.set_data``, ``Objective.get_objective`` and
  ``Objective.evaluate_result``.
- ``.. benchopt-components:: datasets`` (or ``solvers``) renders a table of
  the components with their parameters and requirements. ``:attrs:`` adds
  columns for class attributes, e.g. ``:attrs: task``.
- ``.. benchopt-registry:: package.module.DICT`` renders a dict of functions,
  such as a metrics registry. ``:flag:`` names a set of keys to mark, with
  the column title given by ``:flag-label:``.

The first two directives parse the source files instead of importing them,
so the documentation builds without the dependencies of every component.

The benchmark is the parent folder of ``conf.py``. Set
``benchopt_source_url`` in ``conf.py`` to link each component to its source,
e.g. ``"https://github.com/org/bench/blob/main/{path}"``.
"""

import ast
import importlib
import inspect
from pathlib import Path

from benchopt.benchmark import Benchmark
from benchopt.utils.dynamic_modules import skip_import_ctx
from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.ext.napoleon import Config as NapoleonConfig
from sphinx.ext.napoleon.docstring import NumpyDocstring
from sphinx.util.docutils import SphinxDirective


# --- helpers --------------------------------------------------------------


def _source_link(env, path, label):
    url = env.config.benchopt_source_url
    rel = path.relative_to(Path(env.app.confdir).parent).as_posix()
    if not url:
        return f"``{label}``"
    return f"`{label} <{url.format(path=rel)}>`__"


def _find_class(module_file, name):
    tree = ast.parse(module_file.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _arg_names(func):
    args = func.args
    names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    names = [n for n in names if n != "self"]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    return names


def _returned_keys(func):
    """Keys of the dict returned by ``func``, when it is a literal."""
    keys = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        value = node.value
        if isinstance(value, ast.Call) and getattr(value.func, "id", "") == "dict":
            for kw in value.keywords:
                keys.append(kw.arg if kw.arg else f"**{ast.unparse(kw.value)}")
        elif isinstance(value, ast.Dict):
            for k, v in zip(value.keys, value.values):
                if k is None:
                    keys.append(f"**{ast.unparse(v)}")
                elif isinstance(k, ast.Constant):
                    keys.append(str(k.value))
    return list(dict.fromkeys(keys))


def _summary(doc):
    """First paragraph of a docstring, on one line."""
    doc = inspect.cleandoc(doc or "")
    return " ".join(doc.split("\n\n")[0].split()) if doc else ""


class _RstDirective(SphinxDirective):
    """Directive that builds reST lines and parses them in place."""

    def rst_lines(self):
        raise NotImplementedError

    def run(self):
        node = nodes.section()
        node.document = self.state.document
        content = StringList(self.rst_lines(), source=self.get_source_info()[0])
        self.state.nested_parse(content, self.content_offset, node, match_titles=True)
        return node.children


# --- benchopt-interface ---------------------------------------------------


class InterfaceDirective(_RstDirective):
    """Data flow between Dataset, Objective and Solver."""

    def rst_lines(self):
        objective_file = Path(self.env.app.confdir).parent / "objective.py"
        self.env.note_dependency(str(objective_file))
        cls = _find_class(objective_file, "Objective")
        if cls is None:
            raise self.error(f"No Objective class in {objective_file}")
        methods = {
            node.name: node
            for node in cls.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        napoleon = NapoleonConfig(napoleon_use_param=True, napoleon_use_rtype=True)
        link = _source_link(self.env, objective_file, "objective.py")

        steps = [
            (
                "Dataset → Objective",
                "``Dataset.get_data()`` returns a dict whose keys are the "
                "arguments of ``Objective.set_data``",
                "set_data",
                _arg_names,
            ),
            (
                "Objective → Solver",
                "``Objective.get_objective()`` returns a dict whose keys are "
                "the arguments of ``Solver.set_objective``",
                "get_objective",
                _returned_keys,
            ),
            (
                "Solver → Objective",
                "``Solver.get_result()`` returns a dict whose keys are the "
                "arguments of ``Objective.evaluate_result``",
                "evaluate_result",
                _arg_names,
            ),
        ]
        lines = [
            f"The contract is read from {link}: each step is a dict passed "
            "from one component to the next.",
            "",
        ]
        for title, intro, method, get_keys in steps:
            lines += [title, "~" * len(title), ""]
            func = methods.get(method)
            if func is None:
                lines += [f"*The objective does not define* ``{method}``.", ""]
                continue
            keys = ", ".join(f"``{k}``" for k in get_keys(func))
            doc = str(NumpyDocstring(ast.get_docstring(func) or "", napoleon))
            lines += [f"{intro}: {keys}.", "", *doc.splitlines(), ""]
        return lines


# --- benchopt-components --------------------------------------------------


def _literal_attrs(cls_node, names):
    values = {}
    for node in cls_node.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    try:
                        values[target.id] = ast.literal_eval(node.value)
                    except ValueError:
                        values[target.id] = ast.unparse(node.value)
    return values


def _static_attr(comp, name):
    """The attribute, or a note when it is not a literal in the source."""
    try:
        return getattr(comp, name)
    except AttributeError:
        return "*computed at import*"


class ComponentsDirective(_RstDirective):
    """Table of the datasets or solvers of the benchmark."""

    required_arguments = 1
    option_spec = {"attrs": directives.unchanged}

    def rst_lines(self):
        kind = self.arguments[0]
        if kind not in ("datasets", "solvers"):
            raise self.error("Argument must be 'datasets' or 'solvers'.")
        attrs = [a.strip() for a in self.options.get("attrs", "").split(",")]
        attrs = [a for a in attrs if a]
        cls_name = "Dataset" if kind == "datasets" else "Solver"

        header = ["Name", *attrs, "Description", "Parameters", "Requirements"]
        lines = [".. list-table::", "   :header-rows: 1", ""]
        lines += [f"   * - {header[0]}"] + [f"     - {h}" for h in header[1:]]

        # Read from the source files, without the components' dependencies.
        with skip_import_ctx():
            benchmark = Benchmark(Path(self.env.app.confdir).parent)
            components = getattr(benchmark, f"get_{kind}")()
        for comp in sorted(components, key=lambda c: c.name.lower()):
            path = Path(comp._module_filename)
            self.env.note_dependency(str(path))
            cls_node = _find_class(path, cls_name)
            doc = ast.get_docstring(cls_node) if cls_node else ""
            values = _literal_attrs(cls_node, attrs) if cls_node else {}
            params = _static_attr(comp, "parameters")
            if isinstance(params, dict):
                params = "\n\n".join(f"``{k}``: ``{v!r}``" for k, v in params.items())
            reqs = _static_attr(comp, "requirements")
            if isinstance(reqs, list):
                reqs = ", ".join(f"``{r}``" for r in reqs)
            cells = [
                _source_link(self.env, path, comp.name),
                *(f"``{values[a]}``" if a in values else "" for a in attrs),
                _summary(doc),
                params,
                reqs,
            ]
            for i, cell in enumerate(cells):
                prefix = "   * - " if i == 0 else "     - "
                cell_lines = cell.splitlines() or [""]
                lines.append(prefix + cell_lines[0])
                lines += ["       " + c for c in cell_lines[1:]]
        return lines + [""]


# --- benchopt-registry ----------------------------------------------------


def _import_object(dotted):
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


class RegistryDirective(_RstDirective):
    """Table of a dict mapping names to documented functions."""

    required_arguments = 1
    option_spec = {
        "flag": directives.unchanged,
        "flag-label": directives.unchanged,
    }

    def rst_lines(self):
        registry = _import_object(self.arguments[0])
        flagged = (
            set(_import_object(self.options["flag"]))
            if "flag" in self.options
            else None
        )
        header = ["Name", "Function", "Description"]
        if flagged is not None:
            header.append(self.options.get("flag-label", "Flag"))
        lines = [".. list-table::", "   :header-rows: 1", ""]
        lines += [f"   * - {header[0]}"] + [f"     - {h}" for h in header[1:]]
        for name, func in registry.items():
            target = f"{func.__module__}.{func.__qualname__}"
            cells = [f"``{name}``", f":func:`~{target}`", _summary(func.__doc__)]
            if flagged is not None:
                cells.append("yes" if name in flagged else "")
            lines.append(f"   * - {cells[0]}")
            lines += [f"     - {c}" for c in cells[1:]]
        return lines + [""]


def setup(app):
    app.add_config_value("benchopt_source_url", None, "env")
    app.add_directive("benchopt-interface", InterfaceDirective)
    app.add_directive("benchopt-components", ComponentsDirective)
    app.add_directive("benchopt-registry", RegistryDirective)
    return {"version": "0.1", "parallel_read_safe": True}

"""
The rcsetup module contains the validation code for customization using
Matplotlib's rc settings.

Each rc setting is assigned a function used to validate any attempted changes
to that setting.  The validation functions are defined in the rcsetup module,
and are used to construct the rcParams global object which stores the settings
and is referenced throughout Matplotlib.

The default values of the rc settings are set in the default matplotlibrc file.
Any additions or deletions to the parameter set listed here should also be
propagated to the :file:`lib/matplotlib/mpl-data/matplotlibrc` in Matplotlib's
root source directory. New rcparams also need to be added to the RcKeyType enum
in :file:`lib/matplotlib/typing.py`.
"""


import ast
from dataclasses import dataclass
from functools import lru_cache, reduce
from numbers import Real
import operator
import os
import re
from typing import Any, Literal
from collections.abc import Callable

import numpy as np

import matplotlib as mpl
from matplotlib import _api, cbook
from matplotlib.backends import backend_registry
from matplotlib.cbook import ls_mapper
from matplotlib.colors import Colormap, is_color_like
from matplotlib._fontconfig_pattern import parse_fontconfig_pattern
from matplotlib._enums import JoinStyle, CapStyle

# Don't let the original cycler collide with our validating cycler
from cycler import Cycler, concat as cconcat, cycler as ccycler


class ValidateInStrings:
    def __init__(self, key, valid, ignorecase=False, *,
                 _deprecated_since=None):
        """*valid* is a list of legal strings."""
        self.key = key
        self.ignorecase = ignorecase
        self._deprecated_since = _deprecated_since

        def func(s):
            if ignorecase:
                return s.lower()
            else:
                return s
        self.valid = {func(k): k for k in valid}

    def __call__(self, s):
        if self._deprecated_since:
            name, = (k for k, v in globals().items() if v is self)
            _api.warn_deprecated(
                self._deprecated_since, name=name, obj_type="function")
        if self.ignorecase and isinstance(s, str):
            s = s.lower()
        if s in self.valid:
            return self.valid[s]
        msg = (f"{s!r} is not a valid value for {self.key}; supported values "
               f"are {[*self.valid.values()]}")
        if (isinstance(s, str)
                and (s.startswith('"') and s.endswith('"')
                     or s.startswith("'") and s.endswith("'"))
                and s[1:-1] in self.valid):
            msg += "; remove quotes surrounding your string"
        raise ValueError(msg)

    def __repr__(self):
        return (f"{self.__class__.__name__}("
                f"key={self.key!r}, valid={[*self.valid.values()]}, "
                f"ignorecase={self.ignorecase})")

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, ValidateInStrings):
            return NotImplemented
        return (
            self.key,
            self.ignorecase,
            self._deprecated_since,
            tuple(sorted(self.valid.items()))
        ) == (
            other.key,
            other.ignorecase,
            other._deprecated_since,
            tuple(sorted(other.valid.items()))
        )

    def __hash__(self):
        return hash((
            self.key,
            self.ignorecase,
            self._deprecated_since,
            tuple(sorted(self.valid.items()))
        ))


def _single_string_color_list(s, scalar_validator):
    """
    Convert the string *s* to a list of colors interpreting it either as a
    color sequence name, or a string containing single-letter colors.
    """
    try:
        colors = mpl.color_sequences[s]
    except KeyError:
        try:
            # Sometimes, a list of colors might be a single string
            # of single-letter colornames. So give that a shot.
            colors = [scalar_validator(v.strip()) for v in s if v.strip()]
        except ValueError:
            raise ValueError(f'{s!r} is neither a color sequence name nor can '
                             'it be interpreted as a list of colors')

    return colors


@lru_cache
def _listify_validator(scalar_validator, allow_stringlist=False, *,
                       n=None, doc=None):
    def f(s):
        if isinstance(s, str):
            try:
                val = [scalar_validator(v.strip()) for v in s.split(',')
                       if v.strip()]
            except Exception:
                if allow_stringlist:
                    # Special handling for colors
                    val = _single_string_color_list(s, scalar_validator)
                else:
                    raise
        # Allow any ordered sequence type -- generators, np.ndarray, pd.Series
        # -- but not sets, whose iteration order is non-deterministic.
        elif np.iterable(s) and not isinstance(s, (set, frozenset)):
            # The condition on this list comprehension will preserve the
            # behavior of filtering out any empty strings (behavior was
            # from the original validate_stringlist()), while allowing
            # any non-string/text scalar values such as numbers and arrays.
            val = [scalar_validator(v) for v in s
                   if not isinstance(v, str) or v]
        else:
            raise ValueError(
                f"Expected str or other non-set iterable, but got {s}")
        if n is not None and len(val) != n:
            raise ValueError(
                f"Expected {n} values, but there are {len(val)} values in {s}")
        return val

    try:
        f.__name__ = f"{scalar_validator.__name__}list"
    except AttributeError:  # class instance.
        f.__name__ = f"{type(scalar_validator).__name__}List"
    f.__qualname__ = f.__qualname__.rsplit(".", 1)[0] + "." + f.__name__
    f.__doc__ = doc if doc is not None else scalar_validator.__doc__
    return f


def validate_any(s):
    return s
validate_anylist = _listify_validator(validate_any)


def _validate_date(s):
    try:
        np.datetime64(s)
        return s
    except ValueError:
        raise ValueError(
            f'{s!r} should be a string that can be parsed by numpy.datetime64')


def validate_bool(b):
    """Convert b to ``bool`` or raise."""
    if isinstance(b, str):
        b = b.lower()
    if b in ('t', 'y', 'yes', 'on', 'true', '1', 1, True):
        return True
    elif b in ('f', 'n', 'no', 'off', 'false', '0', 0, False):
        return False
    else:
        raise ValueError(f'Cannot convert {b!r} to bool')


def validate_axisbelow(s):
    try:
        return validate_bool(s)
    except ValueError:
        if isinstance(s, str):
            if s == 'line':
                return 'line'
    raise ValueError(f'{s!r} cannot be interpreted as'
                     ' True, False, or "line"')


def validate_dpi(s):
    """Confirm s is string 'figure' or convert s to float or raise."""
    if s == 'figure':
        return s
    try:
        return float(s)
    except ValueError as e:
        raise ValueError(f'{s!r} is not string "figure" and '
                         f'could not convert {s!r} to float') from e


def _make_type_validator(cls, *, allow_none=False):
    """
    Return a validator that converts inputs to *cls* or raises (and possibly
    allows ``None`` as well).
    """

    def validator(s):
        if (allow_none and
                (s is None or cbook._str_lower_equal(s, "none"))):
            if cbook._str_lower_equal(s, "none") and s != "None":
                _api.warn_deprecated(
                    "3.11",
                    message=f"Using the capitalization {s!r} in matplotlibrc for "
                            "*None* is deprecated in %(removal)s and will lead to an "
                            "error from version 3.13 onward. Please use 'None' "
                            "instead."
                )
            return None
        if cls is str and not isinstance(s, str):
            raise ValueError(f'Could not convert {s!r} to str')
        try:
            return cls(s)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f'Could not convert {s!r} to {cls.__name__}') from e

    validator.__name__ = f"validate_{cls.__name__}"
    if allow_none:
        validator.__name__ += "_or_None"
    validator.__qualname__ = (
        validator.__qualname__.rsplit(".", 1)[0] + "." + validator.__name__)
    return validator


validate_string = _make_type_validator(str)
validate_string_or_None = _make_type_validator(str, allow_none=True)
validate_stringlist = _listify_validator(
    validate_string, doc='return a list of strings')
validate_int = _make_type_validator(int)
validate_int_or_None = _make_type_validator(int, allow_none=True)
validate_intlist = _listify_validator(validate_int, n=2)
validate_float = _make_type_validator(float)
validate_float_or_None = _make_type_validator(float, allow_none=True)
validate_floatlist = _listify_validator(
    validate_float)


def _validate_marker(s):
    try:
        return validate_int(s)
    except ValueError:
        try:
            return validate_string(s)
        except ValueError as e:
            raise ValueError('Supported markers are [string, int]') from e


_validate_markerlist = _listify_validator(
    _validate_marker, doc='return a list of markers')


def _validate_pathlike(s):
    if isinstance(s, (str, os.PathLike)):
        # Store value as str because savefig.directory needs to distinguish
        # between "" (cwd) and "." (cwd, but gets updated by user selections).
        return os.fsdecode(s)
    else:
        return validate_string(s)


def validate_fonttype(s):
    """
    Confirm that this is a Postscript or PDF font type that we know how to
    convert to.
    """
    fonttypes = {'type3':    3,
                 'truetype': 42}
    try:
        fonttype = validate_int(s)
    except ValueError:
        try:
            return fonttypes[s.lower()]
        except KeyError as e:
            raise ValueError('Supported Postscript/PDF font types are %s'
                             % list(fonttypes)) from e
    else:
        if fonttype not in fonttypes.values():
            raise ValueError(
                'Supported Postscript/PDF font types are %s' %
                list(fonttypes.values()))
        return fonttype


_auto_backend_sentinel = object()


def validate_backend(s):
    if s is _auto_backend_sentinel or backend_registry.is_valid_backend(s):
        return s
    else:
        msg = (f"'{s}' is not a valid value for backend; supported values are "
               f"{backend_registry.list_all()}")
        raise ValueError(msg)


def _validate_toolbar(s):
    s = ValidateInStrings(
        'toolbar', ['None', 'toolbar2', 'toolmanager'], ignorecase=True)(s)
    if s == 'toolmanager':
        _api.warn_external(
            "Treat the new Tool classes introduced in v1.5 as experimental "
            "for now; the API and rcParam may change in future versions.")
    return s


def validate_color_or_inherit(s):
    """Return a valid color arg."""
    if cbook._str_equal(s, 'inherit'):
        return s
    return validate_color(s)


def validate_color_or_auto(s):
    if cbook._str_equal(s, 'auto'):
        return s
    return validate_color(s)


def _validate_color_or_edge(s):
    if cbook._str_equal(s, 'edge'):
        return s
    return validate_color(s)


def validate_color_for_prop_cycle(s):
    # N-th color cycle syntax can't go into the color cycle.
    if isinstance(s, str) and re.match("^C[0-9]$", s):
        raise ValueError(f"Cannot put cycle reference ({s!r}) in prop_cycler")
    return validate_color(s)


def _validate_color_or_linecolor(s):
    if cbook._str_equal(s, 'linecolor'):
        return s
    elif cbook._str_equal(s, 'mfc') or cbook._str_equal(s, 'markerfacecolor'):
        return 'markerfacecolor'
    elif cbook._str_equal(s, 'mec') or cbook._str_equal(s, 'markeredgecolor'):
        return 'markeredgecolor'
    elif s is None:
        return None
    elif isinstance(s, str) and len(s) == 6 or len(s) == 8:
        stmp = '#' + s
        if is_color_like(stmp):
            return stmp
        if s.lower() == 'none':
            return None
    elif is_color_like(s):
        return s

    raise ValueError(f'{s!r} does not look like a color arg')


def validate_color(s):
    """Return a valid color arg."""
    if isinstance(s, str):
        if s.lower() == 'none':
            return 'none'
        if len(s) == 6 or len(s) == 8:
            stmp = '#' + s
            if is_color_like(stmp):
                return stmp

    if is_color_like(s):
        return s

    # If it is still valid, it must be a tuple (as a string from matplotlibrc).
    try:
        color = ast.literal_eval(s)
    except (SyntaxError, ValueError):
        pass
    else:
        if is_color_like(color):
            return color

    raise ValueError(f'{s!r} does not look like a color arg')


def _validate_color_or_None(s):
    if s is None or cbook._str_equal(s, "None"):
        return None
    return validate_color(s)


validate_colorlist = _listify_validator(
    validate_color, allow_stringlist=True, doc='return a list of colorspecs')


def _validate_cmap(s):
    _api.check_isinstance((str, Colormap), cmap=s)
    return s


def validate_aspect(s):
    if s in ('auto', 'equal'):
        return s
    try:
        return float(s)
    except ValueError as e:
        raise ValueError('not a valid aspect specification') from e


def validate_fontsize_None(s):
    if s is None or s == 'None':
        return None
    else:
        return validate_fontsize(s)


def validate_fontsize(s):
    fontsizes = ['xx-small', 'x-small', 'small', 'medium', 'large',
                 'x-large', 'xx-large', 'smaller', 'larger']
    if isinstance(s, str):
        s = s.lower()
    if s in fontsizes:
        return s
    try:
        return float(s)
    except ValueError as e:
        raise ValueError("%s is not a valid font size. Valid font sizes "
                         "are %s." % (s, ", ".join(fontsizes))) from e


validate_fontsizelist = _listify_validator(validate_fontsize)


def validate_fontweight(s):
    weights = [
        'ultralight', 'light', 'normal', 'regular', 'book', 'medium', 'roman',
        'semibold', 'demibold', 'demi', 'bold', 'heavy', 'extra bold', 'black']
    # Note: Historically, weights have been case-sensitive in Matplotlib
    if s in weights:
        return s
    try:
        return int(s)
    except (ValueError, TypeError) as e:
        raise ValueError(f'{s} is not a valid font weight.') from e


def validate_fontstretch(s):
    stretchvalues = [
        'ultra-condensed', 'extra-condensed', 'condensed', 'semi-condensed',
        'normal', 'semi-expanded', 'expanded', 'extra-expanded',
        'ultra-expanded']
    # Note: Historically, stretchvalues have been case-sensitive in Matplotlib
    if s in stretchvalues:
        return s
    try:
        return int(s)
    except (ValueError, TypeError) as e:
        raise ValueError(f'{s} is not a valid font stretch.') from e


def validate_font_properties(s):
    parse_fontconfig_pattern(s)
    return s


def _validate_mathtext_fallback(s):
    _fallback_fonts = ['cm', 'stix', 'stixsans']
    if isinstance(s, str):
        s = s.lower()
    if s is None or s == 'none':
        return None
    elif s.lower() in _fallback_fonts:
        return s
    else:
        raise ValueError(
            f"{s} is not a valid fallback font name. Valid fallback font "
            f"names are {','.join(_fallback_fonts)}. Passing 'None' will turn "
            "fallback off.")


def validate_whiskers(s):
    try:
        return _listify_validator(validate_float, n=2)(s)
    except (TypeError, ValueError):
        try:
            return float(s)
        except ValueError as e:
            raise ValueError("Not a valid whisker value [float, "
                             "(float, float)]") from e


def validate_ps_distiller(s):
    if isinstance(s, str):
        s = s.lower()
    if s in ('none', None, 'false', False):
        return None
    else:
        return ValidateInStrings('ps.usedistiller', ['ghostscript', 'xpdf'])(s)


# A validator dedicated to the named line styles, based on the items in
# ls_mapper, and a list of possible strings read from Line2D.set_linestyle
_validate_named_linestyle = ValidateInStrings(
    'linestyle',
    [*ls_mapper.keys(), *ls_mapper.values(), 'None', 'none', ' ', ''],
    ignorecase=True)


def _validate_linestyle(ls):
    """
    A validator for all possible line styles, the named ones *and*
    the on-off ink sequences.
    """
    if isinstance(ls, str):
        try:  # Look first for a valid named line style, like '--' or 'solid'.
            return _validate_named_linestyle(ls)
        except ValueError:
            pass
        try:
            ls = ast.literal_eval(ls)  # Parsing matplotlibrc.
        except (SyntaxError, ValueError):
            pass  # Will error with the ValueError at the end.

    def _is_iterable_not_string_like(x):
        # Explicitly exclude bytes/bytearrays so that they are not
        # nonsensically interpreted as sequences of numbers (codepoints).
        return np.iterable(x) and not isinstance(x, (str, bytes, bytearray))

    if _is_iterable_not_string_like(ls):
        if len(ls) == 2 and _is_iterable_not_string_like(ls[1]):
            # (offset, (on, off, on, off, ...))
            offset, onoff = ls
        else:
            # For backcompat: (on, off, on, off, ...); the offset is implicit.
            offset = 0
            onoff = ls

        if (isinstance(offset, Real)
                and len(onoff) % 2 == 0
                and all(isinstance(elem, Real) for elem in onoff)):
            return (offset, onoff)

    raise ValueError(f"linestyle {ls!r} is not a valid on-off ink sequence.")


def _validate_linestyle_or_None(s):
    if s is None or cbook._str_equal(s, "None"):
        return None

    return _validate_linestyle(s)


validate_fillstyle = ValidateInStrings(
    'markers.fillstyle', ['full', 'left', 'right', 'bottom', 'top', 'none'])


validate_fillstylelist = _listify_validator(validate_fillstyle)


def validate_markevery(s):
    """
    Validate the markevery property of a Line2D object.

    Parameters
    ----------
    s : None, int, (int, int), slice, float, (float, float), or list[int]

    Returns
    -------
    None, int, (int, int), slice, float, (float, float), or list[int]
    """
    # Validate s against type slice float int and None
    if isinstance(s, (slice, float, int, type(None))):
        return s
    # Validate s against type tuple
    if isinstance(s, tuple):
        if (len(s) == 2
                and (all(isinstance(e, int) for e in s)
                     or all(isinstance(e, float) for e in s))):
            return s
        else:
            raise TypeError(
                "'markevery' tuple must be pair of ints or of floats")
    # Validate s against type list
    if isinstance(s, list):
        if all(isinstance(e, int) for e in s):
            return s
        else:
            raise TypeError(
                "'markevery' list must have all elements of type int")
    raise TypeError("'markevery' is of an invalid type")


validate_markeverylist = _listify_validator(validate_markevery)


def validate_bbox(s):
    if isinstance(s, str):
        s = s.lower()
        if s == 'tight':
            return s
        if s == 'standard':
            return None
        raise ValueError("bbox should be 'tight' or 'standard'")
    elif s is not None:
        # Backwards compatibility. None is equivalent to 'standard'.
        raise ValueError("bbox should be 'tight' or 'standard'")
    return s


def validate_sketch(s):

    if isinstance(s, str):
        s = s.lower().strip()
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1]
    if s == 'none' or s is None:
        return None
    try:
        return tuple(_listify_validator(validate_float, n=3)(s))
    except ValueError as exc:
        raise ValueError("Expected a (scale, length, randomness) tuple") from exc


def _validate_greaterthan_minushalf(s):
    s = validate_float(s)
    if s > -0.5:
        return s
    else:
        raise RuntimeError(f'Value must be >-0.5; got {s}')


def _validate_greaterequal0_lessequal1(s):
    s = validate_float(s)
    if 0 <= s <= 1:
        return s
    else:
        raise RuntimeError(f'Value must be >=0 and <=1; got {s}')


def _validate_int_greaterequal0(s):
    s = validate_int(s)
    if s >= 0:
        return s
    else:
        raise RuntimeError(f'Value must be >=0; got {s}')


def validate_hatch(s):
    r"""
    Validate a hatch pattern.
    A hatch pattern string can have any sequence of the following
    characters: ``\ / | - + * . x o O _``.
    """
    if not isinstance(s, str):
        raise ValueError("Hatch pattern must be a string")
    _api.check_isinstance(str, hatch_pattern=s)
    unknown = set(s) - {'\\', '/', '|', '-', '+', '*', '.', 'x', 'o', 'O', '_'}
    if unknown:
        raise ValueError("Unknown hatch symbol(s): %s" % list(unknown))
    return s


validate_hatchlist = _listify_validator(validate_hatch)
validate_dashlist = _listify_validator(validate_floatlist)


def _validate_minor_tick_ndivs(n):
    """
    Validate ndiv parameter related to the minor ticks.
    It controls the number of minor ticks to be placed between
    two major ticks.
    """

    if cbook._str_lower_equal(n, 'auto'):
        return n
    try:
        n = _validate_int_greaterequal0(n)
        return n
    except (RuntimeError, ValueError):
        pass

    raise ValueError("'tick.minor.ndivs' must be 'auto' or non-negative int")


_prop_validators = {
        'color': _listify_validator(validate_color_for_prop_cycle,
                                    allow_stringlist=True),
        'linewidth': validate_floatlist,
        'linestyle': _listify_validator(_validate_linestyle),
        'facecolor': validate_colorlist,
        'edgecolor': validate_colorlist,
        'joinstyle': _listify_validator(JoinStyle),
        'capstyle': _listify_validator(CapStyle),
        'fillstyle': validate_fillstylelist,
        'markerfacecolor': validate_colorlist,
        'markersize': validate_floatlist,
        'markeredgewidth': validate_floatlist,
        'markeredgecolor': validate_colorlist,
        'markevery': validate_markeverylist,
        'alpha': validate_floatlist,
        'marker': _validate_markerlist,
        'hatch': validate_hatchlist,
        'dashes': validate_dashlist,
    }
_prop_aliases = {
        'c': 'color',
        'lw': 'linewidth',
        'ls': 'linestyle',
        'fc': 'facecolor',
        'ec': 'edgecolor',
        'mfc': 'markerfacecolor',
        'mec': 'markeredgecolor',
        'mew': 'markeredgewidth',
        'ms': 'markersize',
    }


def cycler(*args, **kwargs):
    """
    Create a `~cycler.Cycler` object much like :func:`cycler.cycler`,
    but includes input validation.

    Call signatures::

      cycler(cycler)
      cycler(label=values, label2=values2, ...)
      cycler(label, values)

    Form 1 copies a given `~cycler.Cycler` object.

    Form 2 creates a `~cycler.Cycler` which cycles over one or more
    properties simultaneously. If multiple properties are given, their
    value lists must have the same length.

    Form 3 creates a `~cycler.Cycler` for a single property. This form
    exists for compatibility with the original cycler. Its use is
    discouraged in favor of the kwarg form, i.e. ``cycler(label=values)``.

    Parameters
    ----------
    cycler : Cycler
        Copy constructor for Cycler.

    label : str
        The property key. Must be a valid `.Artist` property.
        For example, 'color' or 'linestyle'. Aliases are allowed,
        such as 'c' for 'color' and 'lw' for 'linewidth'.

    values : iterable
        Finite-length iterable of the property values. These values
        are validated and will raise a ValueError if invalid.

    Returns
    -------
    Cycler
        A new :class:`~cycler.Cycler` for the given properties.

    Examples
    --------
    Creating a cycler for a single property:

    >>> c = cycler(color=['red', 'green', 'blue'])

    Creating a cycler for simultaneously cycling over multiple properties
    (e.g. red circle, green plus, blue cross):

    >>> c = cycler(color=['red', 'green', 'blue'],
    ...            marker=['o', '+', 'x'])

    """
    if args and kwargs:
        raise TypeError("cycler() can only accept positional OR keyword "
                        "arguments -- not both.")
    elif not args and not kwargs:
        raise TypeError("cycler() must have positional OR keyword arguments")

    if len(args) == 1:
        if not isinstance(args[0], Cycler):
            raise TypeError("If only one positional argument given, it must "
                            "be a Cycler instance.")
        return validate_cycler(args[0])
    elif len(args) == 2:
        pairs = [(args[0], args[1])]
    elif len(args) > 2:
        raise _api.nargs_error('cycler', '0-2', len(args))
    else:
        pairs = kwargs.items()

    validated = []
    for prop, vals in pairs:
        norm_prop = _prop_aliases.get(prop, prop)
        validator = _prop_validators.get(norm_prop, None)
        if validator is None:
            raise TypeError("Unknown artist property: %s" % prop)
        vals = validator(vals)
        # We will normalize the property names as well to reduce
        # the amount of alias handling code elsewhere.
        validated.append((norm_prop, vals))

    return reduce(operator.add, (ccycler(k, v) for k, v in validated))


def _parse_cycler_string(s):
    """
    Parse a string representation of a cycler into a Cycler object safely,
    without using eval().

    Accepts expressions like::

        cycler('color', ['r', 'g', 'b'])
        cycler('color', 'rgb') + cycler('linewidth', [1, 2, 3])
        cycler(c='rgb', lw=[1, 2, 3])
        cycler('c', 'rgb') * cycler('linestyle', ['-', '--'])
    """
    try:
        tree = ast.parse(s, mode='eval')
    except SyntaxError as e:
        raise ValueError(f"Could not parse {s!r}: {e}") from e
    return _eval_cycler_expr(tree.body)


def _eval_cycler_expr(node):
    """Recursively evaluate an AST node to build a Cycler object."""
    if isinstance(node, ast.BinOp):
        left = _eval_cycler_expr(node.left)
        right = _eval_cycler_expr(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Mult):
            return left * right
        raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name)
                and node.func.id in ('cycler', 'concat')):
            raise ValueError(
                "only the 'cycler()' and 'concat()' functions are allowed")
        func = cycler if node.func.id == 'cycler' else cconcat
        args = [_eval_cycler_expr(a) for a in node.args]
        kwargs = {kw.arg: _eval_cycler_expr(kw.value) for kw in node.keywords}
        return func(*args, **kwargs)
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if not isinstance(sl, ast.Slice):
            raise ValueError("only slicing is supported, not indexing")
        s = slice(
            ast.literal_eval(sl.lower) if sl.lower else None,
            ast.literal_eval(sl.upper) if sl.upper else None,
            ast.literal_eval(sl.step) if sl.step else None,
        )
        value = _eval_cycler_expr(node.value)
        return value[s]
    # Allow literal values (int, strings, lists, tuples) as arguments
    # to cycler() and concat().
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        raise ValueError(
            f"Unsupported expression in cycler string: {ast.dump(node)}")


# A validator dedicated to the named legend loc
_validate_named_legend_loc = ValidateInStrings(
    'legend.loc',
    [
        "best",
        "upper right", "upper left", "lower left", "lower right", "right",
        "center left", "center right", "lower center", "upper center",
        "center"],
    ignorecase=True)


def _validate_legend_loc(loc):
    """
    Confirm that loc is a type which rc.Params["legend.loc"] supports.

    .. versionadded:: 3.8

    Parameters
    ----------
    loc : str | int | (float, float) | str((float, float))
        The location of the legend.

    Returns
    -------
    loc : str | int | (float, float) or raise ValueError exception
        The location of the legend.
    """
    if isinstance(loc, str):
        try:
            return _validate_named_legend_loc(loc)
        except ValueError:
            pass
        try:
            loc = ast.literal_eval(loc)
        except (SyntaxError, ValueError):
            pass
    if isinstance(loc, int):
        if 0 <= loc <= 10:
            return loc
    if isinstance(loc, tuple):
        if len(loc) == 2 and all(isinstance(e, Real) for e in loc):
            return loc
    raise ValueError(f"{loc} is not a valid legend location.")


def validate_cycler(s):
    """Return a Cycler object from a string repr or the object itself."""
    if isinstance(s, str):
        try:
            s = _parse_cycler_string(s)
        except Exception as e:
            raise ValueError(f"{s!r} is not a valid cycler construction: {e}"
                             ) from e
    if isinstance(s, Cycler):
        cycler_inst = s
    else:
        raise ValueError(f"Object is not a string or Cycler instance: {s!r}")

    unknowns = cycler_inst.keys - (set(_prop_validators) | set(_prop_aliases))
    if unknowns:
        raise ValueError("Unknown artist properties: %s" % unknowns)

    # Not a full validation, but it'll at least normalize property names
    # A fuller validation would require v0.10 of cycler.
    checker = set()
    for prop in cycler_inst.keys:
        norm_prop = _prop_aliases.get(prop, prop)
        if norm_prop != prop and norm_prop in cycler_inst.keys:
            raise ValueError(f"Cannot specify both {norm_prop!r} and alias "
                             f"{prop!r} in the same prop_cycle")
        if norm_prop in checker:
            raise ValueError(f"Another property was already aliased to "
                             f"{norm_prop!r}. Collision normalizing {prop!r}.")
        checker.update([norm_prop])

    # This is just an extra-careful check, just in case there is some
    # edge-case I haven't thought of.
    assert len(checker) == len(cycler_inst.keys)

    # Now, it should be safe to mutate this cycler
    for prop in cycler_inst.keys:
        norm_prop = _prop_aliases.get(prop, prop)
        cycler_inst.change_key(prop, norm_prop)

    for key, vals in cycler_inst.by_key().items():
        _prop_validators[key](vals)

    return cycler_inst


def validate_hist_bins(s):
    valid_strs = ["auto", "sturges", "fd", "doane", "scott", "rice", "sqrt"]
    if isinstance(s, str) and s in valid_strs:
        return s
    try:
        return int(s)
    except (TypeError, ValueError):
        pass
    try:
        return validate_floatlist(s)
    except ValueError:
        pass
    raise ValueError(f"'hist.bins' must be one of {valid_strs}, an int or"
                     " a sequence of floats")


class _ignorecase(list):
    """A marker class indicating that a list-of-str is case-insensitive."""


def _convert_validator_spec(key, conv):
    if isinstance(conv, list):
        ignorecase = isinstance(conv, _ignorecase)
        return ValidateInStrings(key, conv, ignorecase=ignorecase)
    else:
        return conv


# Mapping of rcParams to validators.
# Converters given as lists or _ignorecase are converted to ValidateInStrings
# immediately below.
# The rcParams defaults are defined in lib/matplotlib/mpl-data/matplotlibrc, which
# gets copied to matplotlib/mpl-data/matplotlibrc by the setup script.
_validators = {
    "backend":           validate_backend,
    "backend_fallback":  validate_bool,
    "figure.hooks":      validate_stringlist,
    "toolbar":           _validate_toolbar,
    "interactive":       validate_bool,
    "timezone":          validate_string,

    "webagg.port":            validate_int,
    "webagg.address":         validate_string,
    "webagg.open_in_browser": validate_bool,
    "webagg.port_retries":    validate_int,

    # line props
    "lines.linewidth":       validate_float,  # line width in points
    "lines.linestyle":       _validate_linestyle,  # solid line
    "lines.color":           validate_color,  # first color in color cycle
    "lines.marker":          _validate_marker,  # marker name
    "lines.markerfacecolor": validate_color_or_auto,  # default color
    "lines.markeredgecolor": validate_color_or_auto,  # default color
    "lines.markeredgewidth": validate_float,
    "lines.markersize":      validate_float,  # markersize, in points
    "lines.antialiased":     validate_bool,  # antialiased (no jaggies)
    "lines.dash_joinstyle":  JoinStyle,
    "lines.solid_joinstyle": JoinStyle,
    "lines.dash_capstyle":   CapStyle,
    "lines.solid_capstyle":  CapStyle,
    "lines.dashed_pattern":  validate_floatlist,
    "lines.dashdot_pattern": validate_floatlist,
    "lines.dotted_pattern":  validate_floatlist,
    "lines.scale_dashes":    validate_bool,

    # marker props
    "markers.fillstyle": validate_fillstyle,

    # pcolor(mesh) props:
    "pcolor.shading": ["auto", "flat", "nearest", "gouraud"],
    "pcolormesh.snap": validate_bool,

    # patch props
    "patch.linewidth":       validate_float,  # line width in points
    "patch.edgecolor":       validate_color,
    "patch.force_edgecolor": validate_bool,
    "patch.facecolor":       validate_color,  # first color in cycle
    "patch.antialiased":     validate_bool,  # antialiased (no jaggies)

    # hatch props
    "hatch.color":     _validate_color_or_edge,
    "hatch.linewidth": validate_float,

    # Histogram properties
    "hist.bins": validate_hist_bins,

    # Boxplot properties
    "boxplot.notch":       validate_bool,
    "boxplot.vertical":    validate_bool,
    "boxplot.whiskers":    validate_whiskers,
    "boxplot.bootstrap":   validate_int_or_None,
    "boxplot.patchartist": validate_bool,
    "boxplot.showmeans":   validate_bool,
    "boxplot.showcaps":    validate_bool,
    "boxplot.showbox":     validate_bool,
    "boxplot.showfliers":  validate_bool,
    "boxplot.meanline":    validate_bool,

    "boxplot.flierprops.color":           validate_color,
    "boxplot.flierprops.marker":          _validate_marker,
    "boxplot.flierprops.markerfacecolor": validate_color_or_auto,
    "boxplot.flierprops.markeredgecolor": validate_color,
    "boxplot.flierprops.markeredgewidth": validate_float,
    "boxplot.flierprops.markersize":      validate_float,
    "boxplot.flierprops.linestyle":       _validate_linestyle,
    "boxplot.flierprops.linewidth":       validate_float,

    "boxplot.boxprops.color":     validate_color,
    "boxplot.boxprops.linewidth": validate_float,
    "boxplot.boxprops.linestyle": _validate_linestyle,

    "boxplot.whiskerprops.color":     validate_color,
    "boxplot.whiskerprops.linewidth": validate_float,
    "boxplot.whiskerprops.linestyle": _validate_linestyle,

    "boxplot.capprops.color":     validate_color,
    "boxplot.capprops.linewidth": validate_float,
    "boxplot.capprops.linestyle": _validate_linestyle,

    "boxplot.medianprops.color":     validate_color,
    "boxplot.medianprops.linewidth": validate_float,
    "boxplot.medianprops.linestyle": _validate_linestyle,

    "boxplot.meanprops.color":           validate_color,
    "boxplot.meanprops.marker":          _validate_marker,
    "boxplot.meanprops.markerfacecolor": validate_color,
    "boxplot.meanprops.markeredgecolor": validate_color,
    "boxplot.meanprops.markersize":      validate_float,
    "boxplot.meanprops.linestyle":       _validate_linestyle,
    "boxplot.meanprops.linewidth":       validate_float,

    # font props
    "font.enable_last_resort":     validate_bool,
    "font.family":     validate_stringlist,  # used by text object
    "font.style":      validate_string,
    "font.variant":    validate_string,
    "font.stretch":    validate_fontstretch,
    "font.weight":     validate_fontweight,
    "font.size":       validate_float,  # Base font size in points
    "font.serif":      validate_stringlist,
    "font.sans-serif": validate_stringlist,
    "font.cursive":    validate_stringlist,
    "font.fantasy":    validate_stringlist,
    "font.monospace":  validate_stringlist,

    # text props
    "text.color":          validate_color,
    "text.usetex":         validate_bool,
    "text.latex.engine":   ["latex", "latex+dvipng"],
    "text.latex.preamble": validate_string,
    "text.hinting":        ["default", "no_autohint", "force_autohint",
                            "no_hinting", "auto", "native", "either", "none"],
    "text.hinting_factor": validate_int_or_None,
    "text.kerning_factor": validate_int_or_None,
    "text.antialiased":    validate_bool,
    "text.parse_math":     validate_bool,
    "text.language":       validate_string_or_None,

    "mathtext.cal":            validate_font_properties,
    "mathtext.rm":             validate_font_properties,
    "mathtext.tt":             validate_font_properties,
    "mathtext.it":             validate_font_properties,
    "mathtext.bf":             validate_font_properties,
    "mathtext.bfit":           validate_font_properties,
    "mathtext.sf":             validate_font_properties,
    "mathtext.fontset":        ["dejavusans", "dejavuserif", "cm", "stix",
                                "stixsans", "custom"],
    "mathtext.default":        ["rm", "cal", "bfit", "it", "tt", "sf", "bf", "default",
                                "bb", "frak", "scr", "regular", "normal"],
    "mathtext.fallback":       _validate_mathtext_fallback,

    "image.aspect":              validate_aspect,  # equal, auto, a number
    "image.interpolation":       validate_string,
    "image.interpolation_stage": ["auto", "data", "rgba"],
    "image.cmap":                _validate_cmap,  # gray, jet, etc.
    "image.lut":                 validate_int,  # lookup table
    "image.origin":              ["upper", "lower"],
    "image.resample":            validate_bool,
    # Specify whether vector graphics backends will combine all images on a
    # set of Axes into a single composite image
    "image.composite_image": validate_bool,

    # contour props
    "contour.negative_linestyle": _validate_linestyle,
    "contour.corner_mask":        validate_bool,
    "contour.linewidth":          validate_float_or_None,
    "contour.algorithm":          ["mpl2005", "mpl2014", "serial", "threaded"],

    # errorbar props
    "errorbar.capsize": validate_float,
    "errorbar.capthick": validate_float_or_None,
    "errorbar.elinewidth": validate_float_or_None,

    # axis props
    # alignment of x/y axis title
    "xaxis.labellocation": ["left", "center", "right"],
    "yaxis.labellocation": ["bottom", "center", "top"],

    # Axes props
    "axes.axisbelow":        validate_axisbelow,
    "axes.facecolor":        validate_color,  # background color
    "axes.edgecolor":        validate_color,  # edge color
    "axes.linewidth":        validate_float,  # edge linewidth

    "axes.spines.left":      validate_bool,  # Set visibility of axes spines,
    "axes.spines.right":     validate_bool,  # i.e., the lines around the chart
    "axes.spines.bottom":    validate_bool,  # denoting data boundary.
    "axes.spines.top":       validate_bool,

    "axes.spines.left.position":      validate_anylist,
    "axes.spines.right.position":     validate_anylist,
    "axes.spines.bottom.position":    validate_anylist,
    "axes.spines.top.position":       validate_anylist,

    "axes.titlesize":     validate_fontsize,  # Axes title fontsize
    "axes.titlelocation": ["left", "center", "right"],  # Axes title alignment
    "axes.titleweight":   validate_fontweight,  # Axes title font weight
    "axes.titlecolor":    validate_color_or_auto,  # Axes title font color
    # title location, axes units, None means auto
    "axes.titley":        validate_float_or_None,
    # pad from Axes top decoration to title in points
    "axes.titlepad":      validate_float,
    "axes.grid":          validate_bool,  # display grid or not
    "axes.grid.which":    ["minor", "both", "major"],  # which grids are drawn
    "axes.grid.axis":     ["x", "y", "both"],  # grid type
    "axes.labelsize":     validate_fontsize,  # fontsize of x & y labels
    "axes.labelpad":      validate_float,  # space between label and axis
    "axes.labelweight":   validate_fontweight,  # fontsize of x & y labels
    "axes.labelcolor":    validate_color,  # color of axis label
    # use scientific notation if log10 of the axis range is smaller than the
    # first or larger than the second
    "axes.formatter.limits": validate_intlist,
    # use current locale to format ticks
    "axes.formatter.use_locale": validate_bool,
    "axes.formatter.use_mathtext": validate_bool,
    # minimum exponent to format in scientific notation
    "axes.formatter.min_exponent": validate_int,
    "axes.formatter.useoffset": validate_bool,
    "axes.formatter.offset_threshold": validate_int,
    "axes.unicode_minus": validate_bool,
    # This entry can be either a cycler object or a string repr of a
    # cycler-object, which is parsed safely via AST.
    "axes.prop_cycle": validate_cycler,
    # If "data", axes limits are set close to the data.
    # If "round_numbers" axes limits are set to the nearest round numbers.
    "axes.autolimit_mode": ["data", "round_numbers"],
    "axes.xmargin": _validate_greaterthan_minushalf,  # margin added to xaxis
    "axes.ymargin": _validate_greaterthan_minushalf,  # margin added to yaxis
    "axes.zmargin": _validate_greaterthan_minushalf,  # margin added to zaxis

    "polaraxes.grid":    validate_bool,  # display polar grid or not
    "axes3d.grid":       validate_bool,  # display 3d grid
    "axes3d.automargin": validate_bool,  # automatically add margin when
                                         # manually setting 3D axis limits

    "axes3d.xaxis.panecolor":    validate_color,  # 3d background pane
    "axes3d.yaxis.panecolor":    validate_color,  # 3d background pane
    "axes3d.zaxis.panecolor":    validate_color,  # 3d background pane

    "axes3d.depthshade": validate_bool,  # depth shade for 3D scatter plots
    "axes3d.depthshade_minalpha": validate_float,  # min alpha value for depth shading

    "axes3d.mouserotationstyle": ["azel", "trackball", "sphere", "arcball"],
    "axes3d.trackballsize": validate_float,
    "axes3d.trackballborder": validate_float,
    "axes3d.snap_rotation": validate_float,

    # scatter props
    "scatter.marker":     _validate_marker,
    "scatter.edgecolors": validate_string,

    "date.epoch": _validate_date,
    "date.autoformatter.year":        validate_string,
    "date.autoformatter.month":       validate_string,
    "date.autoformatter.day":         validate_string,
    "date.autoformatter.hour":        validate_string,
    "date.autoformatter.minute":      validate_string,
    "date.autoformatter.second":      validate_string,
    "date.autoformatter.microsecond": validate_string,

    'date.converter':          ['auto', 'concise'],
    # for auto date locator, choose interval_multiples
    'date.interval_multiples': validate_bool,

    # legend properties
    "legend.fancybox": validate_bool,
    "legend.loc": _validate_legend_loc,

    # the number of points in the legend line
    "legend.numpoints":      validate_int,
    # the number of points in the legend line for scatter
    "legend.scatterpoints":  validate_int,
    "legend.fontsize":       validate_fontsize,
    "legend.title_fontsize": validate_fontsize_None,
    # color of the legend
    "legend.labelcolor":     _validate_color_or_linecolor,
    # the relative size of legend markers vs. original
    "legend.markerscale":    validate_float,
    # using dict in rcParams not yet supported, so make sure it is bool
    "legend.shadow":         validate_bool,
    # whether or not to draw a frame around legend
    "legend.frameon":        validate_bool,
    # alpha value of the legend frame
    "legend.framealpha":     validate_float_or_None,
    # linewidth of legend frame
    "legend.linewidth": validate_float_or_None,

    # The following dimensions are in fraction of the font size unless noted.
    "legend.borderpad":      validate_float,  # units are fontsize
    # the vertical space between the legend entries
    "legend.labelspacing":   validate_float,
    # the length of the legend lines
    "legend.handlelength":   validate_float,
    # the length of the legend lines
    "legend.handleheight":   validate_float,
    # the space between the legend line and legend text
    "legend.handletextpad":  validate_float,
    # the border between the Axes and legend edge
    "legend.borderaxespad":  validate_float,
    # the border between the Axes and legend edge
    "legend.columnspacing":  validate_float,
    "legend.facecolor":      validate_color_or_inherit,
    "legend.edgecolor":      validate_color_or_inherit,

    # tick properties
    "xtick.top":           validate_bool,      # draw ticks on top side
    "xtick.bottom":        validate_bool,      # draw ticks on bottom side
    "xtick.labeltop":      validate_bool,      # draw label on top
    "xtick.labelbottom":   validate_bool,      # draw label on bottom
    "xtick.major.size":    validate_float,     # major xtick size in points
    "xtick.minor.size":    validate_float,     # minor xtick size in points
    "xtick.major.width":   validate_float,     # major xtick width in points
    "xtick.minor.width":   validate_float,     # minor xtick width in points
    "xtick.major.pad":     validate_float,     # distance to label in points
    "xtick.minor.pad":     validate_float,     # distance to label in points
    "xtick.color":         validate_color,     # color of xticks
    "xtick.labelcolor":    validate_color_or_inherit,  # color of xtick labels
    "xtick.minor.visible": validate_bool,      # visibility of minor xticks
    "xtick.minor.top":     validate_bool,      # draw top minor xticks
    "xtick.minor.bottom":  validate_bool,      # draw bottom minor xticks
    "xtick.major.top":     validate_bool,      # draw top major xticks
    "xtick.major.bottom":  validate_bool,      # draw bottom major xticks
    # number of minor xticks
    "xtick.minor.ndivs":   _validate_minor_tick_ndivs,
    "xtick.labelsize":     validate_fontsize,  # fontsize of xtick labels
    "xtick.direction":     ["out", "in", "inout"],  # direction of xticks
    "xtick.alignment":     ["center", "right", "left"],

    "ytick.left":          validate_bool,      # draw ticks on left side
    "ytick.right":         validate_bool,      # draw ticks on right side
    "ytick.labelleft":     validate_bool,      # draw tick labels on left side
    "ytick.labelright":    validate_bool,      # draw tick labels on right side
    "ytick.major.size":    validate_float,     # major ytick size in points
    "ytick.minor.size":    validate_float,     # minor ytick size in points
    "ytick.major.width":   validate_float,     # major ytick width in points
    "ytick.minor.width":   validate_float,     # minor ytick width in points
    "ytick.major.pad":     validate_float,     # distance to label in points
    "ytick.minor.pad":     validate_float,     # distance to label in points
    "ytick.color":         validate_color,     # color of yticks
    "ytick.labelcolor":    validate_color_or_inherit,  # color of ytick labels
    "ytick.minor.visible": validate_bool,      # visibility of minor yticks
    "ytick.minor.left":    validate_bool,      # draw left minor yticks
    "ytick.minor.right":   validate_bool,      # draw right minor yticks
    "ytick.major.left":    validate_bool,      # draw left major yticks
    "ytick.major.right":   validate_bool,      # draw right major yticks
    # number of minor yticks
    "ytick.minor.ndivs":   _validate_minor_tick_ndivs,
    "ytick.labelsize":     validate_fontsize,  # fontsize of ytick labels
    "ytick.direction":     ["out", "in", "inout"],  # direction of yticks
    "ytick.alignment":     [
        "center", "top", "bottom", "baseline", "center_baseline"],

    "grid.color":        validate_color,  # grid color
    "grid.linestyle":    _validate_linestyle,  # solid
    "grid.linewidth":    validate_float,     # in points
    "grid.alpha":        validate_float,

    "grid.major.color":        _validate_color_or_None,  # grid color
    "grid.major.linestyle":    _validate_linestyle_or_None,  # solid
    "grid.major.linewidth":    validate_float_or_None,     # in points
    "grid.major.alpha":        validate_float_or_None,

    "grid.minor.color":        _validate_color_or_None,  # grid color
    "grid.minor.linestyle":    _validate_linestyle_or_None,  # solid
    "grid.minor.linewidth":    validate_float_or_None,     # in points
    "grid.minor.alpha":        validate_float_or_None,

    # figure props
    # figure title
    "figure.titlesize":   validate_fontsize,
    "figure.titleweight": validate_fontweight,

    # figure labels
    "figure.labelsize":   validate_fontsize,
    "figure.labelweight": validate_fontweight,

    # figure size in inches: width by height
    "figure.figsize":          _listify_validator(validate_float, n=2),
    "figure.dpi":              validate_float,
    "figure.facecolor":        validate_color,
    "figure.edgecolor":        validate_color,
    "figure.frameon":          validate_bool,
    "figure.autolayout":       validate_bool,
    "figure.max_open_warning": validate_int,
    "figure.raise_window":     validate_bool,

    "figure.subplot.left":   validate_float,
    "figure.subplot.right":  validate_float,
    "figure.subplot.bottom": validate_float,
    "figure.subplot.top":    validate_float,
    "figure.subplot.wspace": validate_float,
    "figure.subplot.hspace": validate_float,

    "figure.constrained_layout.use": validate_bool,  # run constrained_layout?
    # wspace and hspace are fraction of adjacent subplots to use for space.
    # Much smaller than above because we don't need room for the text.
    "figure.constrained_layout.hspace": validate_float,
    "figure.constrained_layout.wspace": validate_float,
    # buffer around the Axes, in inches.
    "figure.constrained_layout.h_pad": validate_float,
    "figure.constrained_layout.w_pad": validate_float,

    # Saving figure's properties
    'savefig.dpi':          validate_dpi,
    'savefig.facecolor':    validate_color_or_auto,
    'savefig.edgecolor':    validate_color_or_auto,
    'savefig.orientation':  ['landscape', 'portrait'],
    "savefig.format":       validate_string,
    "savefig.bbox":         validate_bbox,  # "tight", or "standard" (= None)
    "savefig.pad_inches":   validate_float,
    # default directory in savefig dialog box
    "savefig.directory":    _validate_pathlike,
    "savefig.transparent":  validate_bool,

    "macos.app_icon":     ["system", "light", "dark"],
    "macos.appearance":   ["system", "light", "dark"],
    "macos.window_mode":  ["system", "tab", "window"],
    "macosx.window_mode": ["system", "tab", "window"],

    "tk.window_focus": validate_bool,  # Maintain shell focus for TkAgg

    # Set the papersize/type
    "ps.papersize":       _ignorecase(
                                ["figure", "letter", "legal", "ledger",
                                 *[f"{ab}{i}" for ab in "ab" for i in range(11)]]),
    "ps.useafm":          validate_bool,
    # use ghostscript or xpdf to distill ps output
    "ps.usedistiller":    validate_ps_distiller,
    "ps.distiller.res":   validate_int,  # dpi
    "ps.fonttype":        validate_fonttype,  # 3 (Type3) or 42 (Truetype)
    "pdf.compression":    validate_int,  # 0-9 compression level; 0 to disable
    "pdf.inheritcolor":   validate_bool,  # skip color setting commands
    # use only the 14 PDF core fonts embedded in every PDF viewing application
    "pdf.use14corefonts": validate_bool,
    "pdf.fonttype":       validate_fonttype,  # 3 (Type3) or 42 (Truetype)

    "pgf.texsystem": ["xelatex", "lualatex", "pdflatex"],  # latex variant used
    "pgf.rcfonts":   validate_bool,  # use mpl's rc settings for font config
    "pgf.preamble":  validate_string,  # custom LaTeX preamble

    # write raster image data into the svg file
    "svg.image_inline": validate_bool,
    "svg.fonttype": ["none", "path"],  # save text as text ("none") or "paths"
    "svg.hashsalt": validate_string_or_None,
    "svg.id": validate_string_or_None,

    # set this when you want to generate hardcopy docstring
    "docstring.hardcopy": validate_bool,

    "path.simplify":           validate_bool,
    "path.simplify_threshold": _validate_greaterequal0_lessequal1,
    "path.snap":               validate_bool,
    "path.sketch":             validate_sketch,
    "path.effects":            validate_anylist,
    "agg.path.chunksize":      validate_int,  # 0 to disable chunking

    # key-mappings (multi-character mappings should be a list/tuple)
    "keymap.fullscreen": validate_stringlist,
    "keymap.home":       validate_stringlist,
    "keymap.back":       validate_stringlist,
    "keymap.forward":    validate_stringlist,
    "keymap.pan":        validate_stringlist,
    "keymap.zoom":       validate_stringlist,
    "keymap.save":       validate_stringlist,
    "keymap.quit":       validate_stringlist,
    "keymap.quit_all":   validate_stringlist,  # e.g.: "W", "cmd+W", "Q"
    "keymap.grid":       validate_stringlist,
    "keymap.grid_minor": validate_stringlist,
    "keymap.yscale":     validate_stringlist,
    "keymap.xscale":     validate_stringlist,
    "keymap.help":       validate_stringlist,
    "keymap.copy":       validate_stringlist,

    # Animation settings
    "animation.html":         ["auto", "html5", "jshtml", "none"],
    # Limit, in MB, of size of base64 encoded animation in HTML
    # (i.e. IPython notebook)
    "animation.embed_limit":  validate_float,
    "animation.writer":       validate_string,
    "animation.codec":        validate_string,
    "animation.bitrate":      validate_int,
    # Controls image format when frames are written to disk
    "animation.frame_format": ["png", "jpeg", "tiff", "raw", "rgba", "ppm",
                               "sgi", "bmp", "pbm", "svg"],
    # Path to ffmpeg binary. If just binary name, subprocess uses $PATH.
    "animation.ffmpeg_path":  _validate_pathlike,
    # Additional arguments for ffmpeg movie writer (using pipes)
    "animation.ffmpeg_args":  validate_stringlist,
    # Path to convert binary. If just binary name, subprocess uses $PATH.
    "animation.convert_path": _validate_pathlike,
    # Additional arguments for convert movie writer (using pipes)
    "animation.convert_args": validate_stringlist,

    # Classic (pre 2.0) compatibility mode
    # This is used for things that are hard to make backward compatible
    # with a sane rcParam alone.  This does *not* turn on classic mode
    # altogether.  For that use `matplotlib.style.use("classic")`.
    "_internal.classic_mode": validate_bool
}
_hardcoded_defaults = {  # Defaults not inferred from
    # lib/matplotlib/mpl-data/matplotlibrc...
    # ... because they are private:
    "_internal.classic_mode": False,
    # ... because they are deprecated:
    # No current deprecations.
    # backend is handled separately when constructing rcParamsDefault.
}
_validators = {k: _convert_validator_spec(k, conv)
               for k, conv in _validators.items()}


# The following types are a temporary solution to be able to define reasonable types
# for _Param(). They are currently only used for documentation. Eventually, they
# should be reconciled with matplotlib.typing. However, this would cause non-trivial
# circular dependencies between matploblib.rcsetup and matplotlib.typing.
# Resolving this will require a dedicated effort.

type _FontSizeType = float | Literal[
    'xx-small', 'x-small', 'small', 'medium', 'large', 'x-large', 'xx-large',
    'smaller', 'larger',
]


type _FontWeightType = int | Literal[
    'ultralight', 'light', 'normal', 'regular', 'book', 'medium', 'roman',
    'semibold', 'demibold', 'demi', 'bold', 'heavy', 'extra bold', 'black',
]


type _FontStretchType = int | Literal[
    'ultra-condensed', 'extra-condensed', 'condensed', 'semi-condensed',
    'normal', 'semi-expanded', 'expanded', 'extra-expanded', 'ultra-expanded',
]


type _MarkerType = int | str


@dataclass(eq=False, frozen=True, slots=True)
class _Param:
    name: str
    default: Any
    type: Any
    # *type* is currently used only for documentation, not for validation,
    # For convenience, we accept type annotations such as int and list[float] | None,
    # but also strings such as ":mpltype:`color`".
    # Since there is no universal supertype for type annotations, we use Any for the
    # type of *type*; otherwise we'd have to use a complicated expression like
    # type | types.UnionType | TypeAliasType | str - and that's even not enough
    # since there is _SpecialForm.
    validator: Callable[[Any], Any] | list[str]
    description: str | None = None


@dataclass(eq=False, frozen=True, slots=True)
class _Section:
    title: str
    description: str | None = None


@dataclass(eq=False, frozen=True, slots=True)
class _Subsection:
    title: str
    description: str | None = None


# Definition of all rcParams. This is currently only used to generate the documentation.
#
# Actual runtime values do still come from the historic sources:
# - available parameters and defaults: lib/matplotlib/mpl-data/matplotlibrc
# - validators: _validators, see above
#
# The structure and format of this definition is not fixed and may change in the future.
# It's a work-in-progress state towards a consistent and more structured definition of
# rcParams that can be used both for documentation and runtime. The goal is to
# eventually eliminate the old sources of defaults and validators and have this be the
# single source of truth.
#
# In the transition phase, consistency is ensured via tests.
_DEFINITION = [
    _Section("Figure"),
    _Param(
        "figure.titlesize",
        default="large",
        type=_FontSizeType,
        validator=validate_fontsize,
        description="Size of the figure title (see `.Figure.suptitle`)."
    ),
    _Param(
        "figure.titleweight",
        default="normal",
        type=_FontWeightType,
        validator=validate_fontweight,
        description="Weight of the figure title (see `.Figure.suptitle`)."
    ),
    _Param(
        "figure.labelsize",
        default="large",
        type=_FontSizeType,
        validator=validate_fontsize,
        description="Size of the figure label (see `.Figure.supxlabel` / "
                    "`.Figure.supylabel`)."
    ),
    _Param(
        "figure.labelweight",
        default="normal",
        type=_FontWeightType,
        validator=validate_fontweight,
        description="Weight of the figure label (see `.Figure.supxlabel` / "
                    "`.Figure.supylabel`)."
    ),
    _Param(
        "figure.figsize",
        default=[6.4, 4.8],
        type=tuple[float, float],
        validator=_listify_validator(validate_float, n=2),
        description="Figure size as (width, height) in inches."
    ),
    _Param(
        "figure.dpi",
        default=100.0,
        type=float,
        validator=validate_float,
        description="Figure resolution in dpi (dots per inch)."
    ),
    _Param(
        "figure.facecolor",
        default="white",
        type=":mpltype:`color`",
        validator=validate_color, description="Color of the figure background."
    ),
    _Param(
        "figure.edgecolor",
        default="white",
        type=":mpltype:`color`",
        validator=validate_color, description="Edge color of the figure background."
    ),
    _Param(
        "figure.frameon",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw the figure background patch."
    ),
    _Param(
        "figure.max_open_warning",
        default=20,
        type=int,
        validator=validate_int,
        description="Maximum number of figures to open through the pyplot interface "
                    "before emitting a warning. If less than one, this feature is "
                    "disabled."
    ),
    _Param(
        "figure.raise_window",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Raise the GUI window to front when show() is called. If set to "
                    "False, we currently do not take any further actions and whether "
                    "the window appears on the front may depend on the GUI framework "
                    "and window manager."
    ),
    _Param(
        "figure.subplot.left",
        default=0.125,
        type=float,
        validator=validate_float,
        description="Position of the left edge of the subplots, as a fraction of "
                    "the figure width. See `.SubplotParams`."
    ),
    _Param(
        "figure.subplot.right",
        default=0.9,
        type=float,
        validator=validate_float,
        description="Position of the right edge of the subplots, as a fraction of "
                    "the figure width. See `.SubplotParams`."
    ),
    _Param(
        "figure.subplot.bottom",
        default=0.11,
        type=float,
        validator=validate_float,
        description="Position of the bottom edge of the subplots, as a fraction of "
                    "the figure height. See `.SubplotParams`."
    ),
    _Param(
        "figure.subplot.top",
        default=0.88,
        type=float,
        validator=validate_float,
        description="Position of the top edge of the subplots, as a fraction of "
                    "the figure height. See `.SubplotParams`."
    ),
    _Param(
        "figure.subplot.wspace",
        default=0.2,
        type=float,
        validator=validate_float,
        description="Width of the padding between subplots, as a fraction of the "
                    "average Axes width. See `.SubplotParams`."
    ),
    _Param(
        "figure.subplot.hspace",
        default=0.2,
        type=float,
        validator=validate_float,
        description="Height of the padding between subplots, as a fraction of the "
                    "average Axes height. See `.SubplotParams`."
    ),
    _Param(
        "figure.autolayout",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to use the tight layout mechanism to adapt subplot "
                    "parameters. See the parameter *tight_layout* of `.Figure` for "
                    "more information."
                    "\n\n"
                    "Note: Only one of the parameters 'figure.autolayout' and "
                    "'figure.constrained_layout.use' can be True at a time."
    ),
    _Param(
        "figure.constrained_layout.use",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to use the constrained layout mechanism to optimize "
                    "figure layout. See the parameter *constrained_layout* of "
                    "`.Figure` for more information."
                    "\n\n"
                    "Note: Only one of the parameters 'figure.autolayout' and "
                    "'figure.constrained_layout.use' can be True at a time."
    ),
    _Param(
        "figure.constrained_layout.h_pad",
        default=0.04167,
        type=float,
        validator=validate_float,
        description="Padding (in inches) around axes; defaults to 3/72 inches, "
                    "i.e. 3 points."
    ),
    _Param(
        "figure.constrained_layout.w_pad",
        default=0.04167,
        type=float,
        validator=validate_float,
        description="Padding (in inches) around axes; defaults to 3/72 inches, "
                    "i.e. 3 points."
    ),
    _Param(
        "figure.constrained_layout.hspace",
        default=0.02,
        type=float,
        validator=validate_float,
        description="Spacing between subplots, relative to the subplot sizes.  Much "
                    "smaller than for tight_layout (figure.subplot.hspace, "
                    "figure.subplot.wspace) as constrained_layout already takes "
                    "surrounding texts (titles, labels, # ticklabels) into account."
    ),
    _Param(
        "figure.constrained_layout.wspace",
        default=0.02,
        type=float,
        validator=validate_float,
        description="Spacing between subplots, relative to the subplot sizes.  Much "
                    "smaller than for tight_layout (figure.subplot.hspace, "
                    "figure.subplot.wspace) as constrained_layout already takes "
                    "surrounding texts (titles, labels, # ticklabels) into account."
    ),
    _Param(
        "figure.hooks",
        default=[],
        type=list[str],
        validator=validate_stringlist,
        description="List of functions that are called after figure creation. "
                    "These can be used to customize the created figure. The "
                    "functions are declared as fully qualified names, e.g. "
                    "'dotted.module.name:function_name'. Each function must have the "
                    "signature ``function(fig: Figure) -> None``."
                    "\n\n"
                    "This is a `.pyplot` feature and is only executed on figures that "
                    "are created via pyplot functions. See also the note in "
                    "`.pyplot.figure`. Figure hooks do not apply to figures "
                    "created through ``Figure()``."
    ),
    _Section("Axes"),
    _Param(
        "axes.facecolor",
        default="white",
        type=":mpltype:`color`",
        validator=validate_color,
        description="Axes background color."
    ),
    _Param(
        "axes.edgecolor",
        default="black",
        type=":mpltype:`color`",
        validator=validate_color,
        description="Axes edge color."
    ),
    _Param(
        "axes.linewidth",
        default=0.8,
        type=float,
        validator=validate_float,
        description="Axes edge line width in points."
    ),
    _Param(
        "axes.grid",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to display the grid."
    ),
    _Param(
        "axes.grid.axis",
        default="both",
        type=Literal["x", "y", "both"],
        validator=["x", "y", "both"],
        description="On which axis the grid is displayed."
    ),
    _Param(
        "axes.grid.which",
        default="major",
        type=Literal["minor", "both", "major"],
        validator=["minor", "both", "major"],
        description="Whether to draw grid lines at major ticks, minor ticks, or both."
    ),
    _Param(
        "axes.titlelocation",
        default="center",
        type=Literal["left", "center", "right"],
        validator=["left", "center", "right"],
        description="Horizontal location of the axes title."
    ),
    _Param(
        "axes.titlesize",
        default="large",
        type=_FontSizeType,
        validator=validate_fontsize,
        description="Font size of the axes title."
    ),
    _Param(
        "axes.titleweight",
        default="normal",
        type=_FontWeightType,
        validator=validate_fontweight,
        description="Font weight of the axes title."
    ),
    _Param(
        "axes.titlecolor",
        default="auto",
        type=':mpltype:`color` or "auto"',
        validator=validate_color_or_auto,
        description="Color of the axes title; 'auto' falls back to 'text.color'."
    ),
    _Param(
        "axes.titley",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="Vertical axes title position.\n\n"
                    "A number specifies the text baseline in "
                    ":ref:`axes coordinates <coordinate-systems>`. "
                    "None enables automatic placement so that the title bottom aligns "
                    "with the top of the Axes and potentially any top tick "
                    "labels.\n\n"
                    "The position will additionally be shifted by 'axes.titlepad'."
    ),
    _Param(
        "axes.titlepad",
        default=6.0,
        type=float,
        validator=validate_float,
        description="Additional space between the Axes and title in points. This "
                    "shifts the title position determined by 'axes.titley'."
    ),
    _Param(
        "axes.labelsize",
        default="medium",
        type=_FontSizeType,
        validator=validate_fontsize,
        description="Font size of the x and y labels."
    ),
    _Param(
        "axes.labelpad",
        default=4.0,
        type=float,
        validator=validate_float,
        description="The space between the axis label and the axis / tick labels, "
                    "in points."
    ),
    _Param(
        "axes.labelweight",
        default="normal",
        type=_FontWeightType,
        validator=validate_fontweight,
        description="Font weight of the x and y labels."
    ),
    _Param(
        "axes.labelcolor",
        default="black",
        type=":mpltype:`color`",
        validator=validate_color,
        description="Color of the axis labels."
    ),
    _Param(
        "axes.axisbelow",
        default="line",
        type=bool | Literal["line"],
        validator=validate_axisbelow,
        description="Whether axis ticks and gridlines are above or below most artists. "
                    "See `~.Axes.set_axisbelow` for details."
    ),
    _Param(
        "axes.formatter.limits",
        default=[-5, 6],
        type=list[int],
        validator=validate_intlist,
        description="use scientific notation if log10 of the axis range is smaller "
                    "than the first or larger than the second"
    ),
    _Param(
        "axes.formatter.use_locale",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to format tick labels according to the user's locale. "
                    "For example, use ',' as a decimal separator in the fr_FR locale."
    ),
    _Param(
        "axes.formatter.use_mathtext",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether `.ScalarFormatter` and `.EngFormatter` use fancy "
                    r"formatting for scientific notation; i.e. :math:`1.2 \times 10^3` "
                    "instead of 1.2e3."
    ),
    _Param(
        "axes.formatter.min_exponent",
        default=0,
        type=int,
        validator=validate_int,
        description="The smallest absolute exponent value that log formatters will "
                    "format as scientific notation; e.g. if set to 3, formatting will "
                    "be 1e-3, 0.01, 0.1, 0, 10, 100, 1e3."
    ),
    _Param(
        "axes.formatter.useoffset",
        default=True,
        type=bool,
        validator=validate_bool,
        description="If True, the tick label formatter will default to labeling ticks "
                    "relative to an offset when the data range is small compared to "
                    "the minimum absolute value of the data."
    ),
    _Param(
        "axes.formatter.offset_threshold",
        default=4,
        type=int,
        validator=validate_int,
        description="When useoffset is True, the offset will be used when it can "
                    "remove at least this number of significant digits from tick "
                    "labels."
    ),
    _Param("axes.spines.left", default=True, type=bool, validator=validate_bool,
            description="Whether to draw the left axis spine."),
    _Param("axes.spines.bottom", default=True, type=bool, validator=validate_bool,
           description="Whether to draw the bottom axis spine."),
    _Param("axes.spines.top", default=True, type=bool, validator=validate_bool,
           description="Whether to draw the top axis spine."),
    _Param("axes.spines.right", default=True, type=bool, validator=validate_bool,
           description="Whether to draw the right axis spine."),
    _Param(
        "axes.unicode_minus",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether formatters will use the Unicode *Minus Sign* symbol "
                    "U+2212 (\N{MINUS SIGN}) rather than the ASCII hyphen U+002D (-) "
                    "for negative numbers. See also "
                    ":doc:`/gallery/text_labels_and_annotations/unicode_minus`."
    ),
    _Param(
        "axes.prop_cycle",
        type=Cycler,
        default=cycler(
            "color",
            [(0.12156862745098039, 0.4666666666666667, 0.7058823529411765),
             (1.0, 0.4980392156862745, 0.054901960784313725),
             (0.17254901960784313, 0.6274509803921569, 0.17254901960784313),
             (0.8392156862745098, 0.15294117647058825, 0.1568627450980392),
             (0.5803921568627451, 0.403921568627451, 0.7411764705882353),
             (0.5490196078431373, 0.33725490196078434, 0.29411764705882354),
             (0.8901960784313725, 0.4666666666666667, 0.7607843137254902),
             (0.4980392156862745, 0.4980392156862745, 0.4980392156862745),
             (0.7372549019607844, 0.7411764705882353, 0.13333333333333333),
             (0.09019607843137255, 0.7450980392156863, 0.8117647058823529)],
        ),
        validator=validate_cycler,
        description="The property cycle used by plotting functions to vary artist "
                    "properties on subsequent calls."
    ),
    _Param(
        "axes.xmargin",
        default=0.05,
        type=float,
        validator=_validate_greaterthan_minushalf,
        description="x margin.  See `~.axes.Axes.margins`."
    ),
    _Param(
        "axes.ymargin",
        default=0.05,
        type=float,
        validator=_validate_greaterthan_minushalf,
        description="y margin.  See `~.axes.Axes.margins`."
    ),
    _Param(
        "axes.zmargin",
        default=0.05,
        type=float,
        validator=_validate_greaterthan_minushalf,
        description="z margin.  See `~.axes.Axes.margins`."
    ),
    _Param(
        "axes.autolimit_mode",
        default="data",
        type=Literal["data", "round_numbers"],
        validator=["data", "round_numbers"],
        description='Whether autoscaling should try to adjust the view limits so that '
                    'there are ticks at the axis edges. See '
                    ':ref:`autoscaling-limit-rounding`.'
    ),
    _Subsection("Polar Axes"),
    _Param(
        "polaraxes.grid",
        default=True,
        type=bool,
        validator=validate_bool,
        description="display grid on polar axes"
    ),
    _Subsection("3D Axes"),
    _Param(
        "axes3d.grid",
        default=True,
        type=bool,
        validator=validate_bool, description="display grid on 3D axes"
    ),
    _Param(
        "axes3d.automargin",
        default=False,
        type=bool,
        validator=validate_bool,
        description="automatically add margin when manually setting 3D axis limits"
    ),
    _Param(
        "axes3d.xaxis.panecolor",
        default=(0.95, 0.95, 0.95, 0.5),
        type=":mpltype:`color`",
        validator=validate_color,
        description="background pane on 3D axes"
    ),
    _Param(
        "axes3d.yaxis.panecolor",
        default=(0.9, 0.9, 0.9, 0.5),
        type=":mpltype:`color`",
        validator=validate_color,
        description="background pane on 3D axes"
    ),
    _Param(
        "axes3d.zaxis.panecolor",
        default=(0.925, 0.925, 0.925, 0.5),
        type=":mpltype:`color`",
        validator=validate_color,
        description="background pane on 3D axes"
    ),
    _Param(
        "axes3d.depthshade",
        default=True,
        type=bool,
        validator=validate_bool,
        description="depth shade for 3D scatter plots"
    ),
    _Param(
        "axes3d.depthshade_minalpha",
        default=0.3,
        type=float,
        validator=validate_float,
        description="minimum alpha value for depth shading"
    ),
    _Param(
        "axes3d.mouserotationstyle",
        default="arcball",
        type=Literal["azel", "trackball", "sphere", "arcball"],
        validator=["azel", "trackball", "sphere", "arcball"],
        description="The way mouse movements are interpreted as 3D rotations. "
                    "See also :ref:`toolkit_mouse-rotation`.",
    ),
    _Param(
        "axes3d.trackballsize",
        default=0.667,
        type=float,
        validator=validate_float,
        description="trackball diameter, in units of the Axes bbox"
    ),
    _Param(
        "axes3d.trackballborder",
        default=0.2,
        type=float,
        validator=validate_float,
        description="trackball border width, in units of the Axes bbox (only for "
                    "'sphere' and 'arcball' style)"
    ),
    _Param(
        "axes3d.snap_rotation",
        default=5.0,
        type=float,
        validator=validate_float,
        description="Snap angle (in degrees) for 3D rotation when holding Control."
    ),
    _Section("Axis"),
    _Param(
        "xaxis.labellocation",
        default="center",
        type=Literal["left", "center", "right"],
        validator=["left", "center", "right"],
        description="Horizontal location of the x-axis label."
    ),
    _Param(
        "yaxis.labellocation",
        default="center",
        type=Literal["bottom", "center", "top"],
        validator=["bottom", "center", "top"],
        description="Vertical location of the y-axis label."
    ),
    _Section(
        "Dates",
        description="Default properties for date tick labels. These are used by the "
                    "`.AutoDateFormatter` when the appropriate time unit is detected. "
                    "See :ref:`date-format` for more information."
    ),
    _Param(
        "date.autoformatter.year", "%Y", str, validate_string,
        description="The strftime format for year ticks."
    ),
    _Param(
        "date.autoformatter.month", "%Y-%m", str, validate_string,
        description="The strftime format for month ticks."
    ),
    _Param(
        "date.autoformatter.day", "%Y-%m-%d", str, validate_string,
        description="The strftime format for day ticks."
    ),
    _Param(
        "date.autoformatter.hour", "%m-%d %H", str, validate_string,
        description="The strftime format for hour ticks."
    ),
    _Param(
        "date.autoformatter.minute", "%d %H:%M", str, validate_string,
        description="The strftime format for minute ticks."
    ),
    _Param(
        "date.autoformatter.second", "%H:%M:%S", str, validate_string,
        description="The strftime format for second ticks."
    ),
    _Param(
        "date.autoformatter.microsecond", "%M:%S.%f", str, validate_string,
        description="The strftime format for microsecond ticks."
    ),
    _Param(
        "date.epoch",
        default="1970-01-01T00:00:00",
        type=str,
        validator=_validate_date,
        description="The reference date for Matplotlib's internal date representation. "
                    "See :doc:`/gallery/ticks/date_precision_and_epochs`."
    ),
    _Param(
        "date.converter",
        default="auto",
        type=Literal["auto", "concise"],
        validator=["auto", "concise"],
        description="The date converter to use."
    ),
    _Param(
        "date.interval_multiples",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether the automatic date converter should use "
                    "interval_multiples."
    ),
    _Section("Ticks"),
    _Subsection("X-Ticks"),
    _Param(
        "xtick.top",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick lines at the top of the Axes."
    ),
    _Param(
        "xtick.bottom",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick lines at the bottom of the Axes."
    ),
    _Param(
        "xtick.labeltop",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick labels at the top of the Axes."
    ),
    _Param(
        "xtick.labelbottom",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick labels at the bottom of the Axes."
    ),
    _Param(
        "xtick.major.size",
        default=3.5,
        type=float,
        validator=validate_float,
        description="Length of the major tick lines in points."
    ),
    _Param(
        "xtick.minor.size",
        default=2.0,
        type=float,
        validator=validate_float,
        description="Length of the minor tick lines in points."
    ),
    _Param(
        "xtick.major.width",
        default=0.8,
        type=float,
        validator=validate_float,
        description="Width of the major tick lines in points."
    ),
    _Param(
        "xtick.minor.width",
        default=0.6,
        type=float,
        validator=validate_float,
        description="Width of the minor tick lines in points."
    ),
    _Param(
        "xtick.major.pad",
        default=3.5,
        type=float,
        validator=validate_float,
        description="Spacing between tick line and tick label of major ticks in points."
    ),
    _Param(
        "xtick.minor.pad",
        default=3.4,
        type=float,
        validator=validate_float,
        description="Spacing between tick line and tick label of minor ticks in points."
    ),
    _Param(
        "xtick.color",
        default="black",
        type=":mpltype:`color`",
        validator=validate_color,
        description="Color of the ticks lines."
    ),
    _Param(
        "xtick.labelcolor",
        default="inherit",
        type=':mpltype:`color` or "inherit"',
        validator=validate_color_or_inherit,
        description="Color of the tick labels. 'inherit' uses the line color of the "
                    "tick lines, see 'xtick.color'."
    ),
    _Param(
        "xtick.labelsize",
        default="medium",
        type=_FontSizeType,
        validator=validate_fontsize,
        description="Font size of the tick labels."
    ),
    _Param(
        "xtick.direction",
        default="out",
        type=Literal["in", "out", "inout"],
        validator=["out", "in", "inout"],
        description="Direction of the tick lines."
    ),
    _Param(
        "xtick.minor.visible",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to draw minor ticks on the x-axis."
    ),
    _Param(
        "xtick.major.top",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw major ticks at the top of the Axes."
    ),
    _Param(
        "xtick.major.bottom",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw major ticks at the bottom of the Axes."
    ),
    _Param(
        "xtick.minor.top",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw minor ticks at the top of the Axes."
    ),
    _Param(
        "xtick.minor.bottom",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw minor ticks at the bottom of the Axes."
    ),
    _Param(
        "xtick.minor.ndivs",
        default="auto",
        type=int | Literal["auto"],
        validator=_validate_minor_tick_ndivs,
        description="Default number of minor ticks in between major ticks, used by "
                    "the `.AutoMinorLocator`."
    ),
    _Param(
        "xtick.alignment",
        default="center",
        type=Literal["center", "right", "left"],
        validator=["center", "right", "left"],
        description="Horizontal alignment of tick labels relative to the tick lines."
    ),
    _Subsection("Y-Ticks"),
    _Param(
        "ytick.left",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick lines at the left of the Axes."
    ),
    _Param(
        "ytick.right",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick lines at the right of the Axes."
    ),
    _Param(
        "ytick.labelleft",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick labels at the left of the Axes."
    ),
    _Param(
        "ytick.labelright",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to draw tick labels at the right of the Axes."
    ),
    _Param(
        "ytick.major.size",
        default=3.5,
        type=float,
        validator=validate_float,
        description="Length of the major tick lines in points."
    ),
    _Param(
        "ytick.minor.size",
        default=2.0,
        type=float,
        validator=validate_float,
        description="Length of the minor tick lines in points."
    ),
    _Param(
        "ytick.major.width",
        default=0.8,
        type=float,
        validator=validate_float,
        description="Width of the major tick lines in points."
    ),
    _Param(
        "ytick.minor.width",
        default=0.6,
        type=float,
        validator=validate_float,
        description="Width of the minor tick lines in points."
    ),
    _Param(
        "ytick.major.pad",
        default=3.5,
        type=float,
        validator=validate_float,
        description="Spacing between tick line and tick label of major ticks in points."
    ),
    _Param(
        "ytick.minor.pad",
        default=3.4,
        type=float,
        validator=validate_float,
        description="Spacing between tick line and tick label of minor ticks in points."
    ),
    _Param(
        "ytick.color",
        default="black",
        type=":mpltype:`color`",
        validator=validate_color,
        description="Color of the tick lines."
    ),
    _Param(
        "ytick.labelcolor",
        default="inherit",
        type=':mpltype:`color` or "inherit"',
        validator=validate_color_or_inherit,
        description="Color of the tick labels. 'inherit' uses the line color of the "
                    "tick lines, see 'ytick.color'."
    ),
    _Param(
        "ytick.labelsize",
        default="medium",
        type=_FontSizeType,
        validator=validate_fontsize,
        description="Font size of the tick labels."
    ),
    _Param(
        "ytick.direction",
        default="out",
        type=Literal["in", "out", "inout"],
        validator=["out", "in", "inout"],
        description="Direction of the tick lines."
    ),
    _Param(
        "ytick.minor.visible",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to draw minor ticks on the y-axis."
    ),
    _Param(
        "ytick.major.left",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw major ticks at the left of the Axes."
    ),
    _Param(
        "ytick.major.right",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw major ticks at the right of the Axes."
    ),
    _Param(
        "ytick.minor.left",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw minor ticks at the left of the Axes."
    ),
    _Param(
        "ytick.minor.right",
        default=True,
        type=bool,
        validator=validate_bool,
        description=" Whether to draw minor ticks at the right of the Axes."
    ),
    _Param(
        "ytick.minor.ndivs",
        default="auto",
        type=int | Literal["auto"],
        validator=_validate_minor_tick_ndivs,
        description="Default number of minor ticks in between major ticks, used by "
                    "the `.AutoMinorLocator`."
    ),
    _Param(
        "ytick.alignment",
        default="center_baseline",
        type=Literal["center", "top", "bottom", "baseline", "center_baseline"],
        validator=["center", "top", "bottom", "baseline", "center_baseline"],
        description="Vertical alignment of tick labels relative to the tick lines."
    ),
    _Section(
        "Grid",
        description="Default properties for grid lines. Grids have the four "
                    "properties: *color*, *linestyle*, *linewidth*, and "
                    "*alpha*. The ``grid.[property]`` parameters apply to both "
                    "major and minor grid lines. They may be overridden by the "
                    "``grid.major.[property]`` and ``grid.minor.[property]``."
    ),
    _Param(
        "grid.color",
        default="#b0b0b0",
        type=":mpltype:`color`",
        validator=validate_color,
        description="Grid line color."
    ),
    _Param(
        "grid.linestyle",
        default="-",
        type=":mpltype:`linestyle`",
        validator=_validate_linestyle,
        description="Grid line style."
    ),
    _Param(
        "grid.linewidth",
        default=0.8,
        type=float,
        validator=validate_float,
        description="Grid line width, in points."
    ),
    _Param(
        "grid.alpha",
        default=1.0,
        type=float,
        validator=validate_float,
        description="Grid line transparency, between 0.0 (fully transparent) and 1.0 "
                    "(opaque)."
    ),
    _Param(
        "grid.major.color",
        default=None,
        type=":mpltype:`color` or None",
        validator=_validate_color_or_None,
        description="Major grid line color. None defaults to 'grid.color'."
    ),
    _Param(
        "grid.major.linestyle",
        default=None,
        type=":mpltype:`linestyle` | None",
        validator=_validate_linestyle_or_None,
        description="Major grid line style. None defaults to 'grid.linestyle'."
    ),
    _Param(
        "grid.major.linewidth",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="Major grid line width. None defaults to 'grid.linewidth'."
    ),
    _Param(
        "grid.major.alpha",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="Major grid line transparency. None defaults to 'grid.alpha'."
    ),
    _Param(
        "grid.minor.color",
        default=None,
        type=":mpltype:`color` or None",
        validator=_validate_color_or_None,
        description="Minor grid line color. None defaults to 'grid.color'."
    ),
    _Param(
        "grid.minor.linestyle",
        default=None,
        type=":mpltype:`linestyle` | None",
        validator=_validate_linestyle_or_None,
        description="Minor grid line style. None defaults to 'grid.linestyle'."
    ),
    _Param(
        "grid.minor.linewidth",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="Minor grid line width. None defaults to 'grid.linewidth'."
    ),
    _Param(
        "grid.minor.alpha",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="Minor grid line transparency. None defaults to 'grid.alpha'."
    ),
    _Section(
        "Legend",
        description="Default legend properties. All entries define defaults for "
                    "parameters of `.Legend` / `.Axes.legend` / `.Figure.legend`."
    ),
    _Param(
        "legend.loc",
        default="best",
        type=str | int | tuple[float, float],
        validator=_validate_legend_loc,
        description="Legend location. See the *loc* parameter in `.Axes.legend`."
    ),
    _Param(
        "legend.frameon",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to draw the legend on a background patch."
    ),
    _Param(
        "legend.framealpha",
        default=0.8,
        type=float | None,
        validator=validate_float_or_None,
        description="Transparency of the legend background patch."
    ),
    _Param(
        "legend.facecolor",
        default="inherit",
        type=':mpltype:`color` or "inherit"',
        validator=validate_color_or_inherit,
        description="Color of the legend background. 'inherit' uses 'axes.facecolor'."
    ),
    _Param(
        "legend.edgecolor",
        default="0.8",
        type=':mpltype:`color` or "inherit"',
        validator=validate_color_or_inherit,
        description="Color of the legend frame. 'inherit' uses 'axes.facecolor'."
    ),
    _Param(
        "legend.linewidth",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="Line width of the legend frame. None uses 'patch.linewidth'."
    ),
    _Param(
        "legend.fancybox",
        default=True,
        type=bool,
        validator=validate_bool,
        description="If True, use a rounded box for the legend box, otherwise a "
                    "rectangle. See the *fancybox* parameter of `.Legend`."
    ),
    _Param(
        "legend.shadow",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to draw a shadow behind the legend."
    ),
    _Param(
        "legend.numpoints",
        default=1,
        type=int,
        validator=validate_int,
        description="Number of marker points in the legend when creating a legend "
                    "entry for a `.Line2D` (line)."
    ),
    _Param(
        "legend.scatterpoints",
        default=1,
        type=int,
        validator=validate_int,
        description="Number of scatter points in the legend when creating a legend "
                    "entry for a `.PathCollection` (scatter plot)."
    ),
    _Param(
        "legend.markerscale",
        default=1.0,
        type=float,
        validator=validate_float,
        description="Relative size of legend markers compared to the data markers."
    ),
    _Param(
        "legend.fontsize",
        default="medium",
        type=_FontSizeType,
        validator=validate_fontsize,
        description="Font size of legend text."
    ),
    _Param(
        "legend.labelcolor",
        default="None",
        type=':mpltype:`color` or {"linecolor", "markerfacecolor", "markeredgecolor"}',
        validator=_validate_color_or_linecolor,
        description="Color of the labels in legend entries. The special values "
                    "'linecolor', 'markerfacecolor', and 'markeredgecolor' "
                    "infer the color from the associated legend handle; i.e. using "
                    "'linecolor' will render the label of a red line also in red."
    ),
    _Param(
        "legend.title_fontsize",
        default=None,
        type=_FontSizeType | None,
        validator=validate_fontsize_None,
        description="Font size of the legend title. None uses 'font.size'."
    ),
    _Param(
        "legend.borderpad",
        default=0.4,
        type=float,
        validator=validate_float,
        description="Spacing between legend content and the border of the legend "
                    "box, in font-size units."
    ),
    _Param(
        "legend.labelspacing",
        default=0.5,
        type=float,
        validator=validate_float,
        description="Vertical spacing between the legend entries, in font-size units."
    ),
    _Param(
        "legend.handlelength",
        default=2.0,
        type=float,
        validator=validate_float,
        description="Length of the legend handles, in font-size units."
    ),
    _Param(
        "legend.handleheight",
        default=0.7,
        type=float,
        validator=validate_float,
        description="Height of the legend handles, in font-size units."
    ),
    _Param(
        "legend.handletextpad",
        default=0.8,
        type=float,
        validator=validate_float,
        description="The pad between the legend handle and text, in font-size units."
    ),
    _Param(
        "legend.borderaxespad",
        default=0.5,
        type=float,
        validator=validate_float,
        description="The pad between the axes and legend border, in font-size units."
    ),
    _Param(
        "legend.columnspacing",
        default=2.0,
        type=float,
        validator=validate_float,
        description="The spacing between columns, in font-size units."
    ),
    _Section(
        "Lines",
        description="Default line properties. Some plotting functions such "
                    "as `~.Axes.plot` may override them with information from the "
                    "property cycle; see :ref:`color_cycle`."
    ),
    _Param(
        "lines.linewidth",
        default=1.5,
        type=float,
        validator=validate_float,
        description="The default line width in points."
    ),
    _Param(
        "lines.linestyle",
        default="-",
        type=":mpltype:`linestyle`",
        validator=_validate_linestyle,
        description="The default line style."
    ),
    _Param(
        "lines.color",
        default="C0",
        type=":mpltype:`color`",
        validator=validate_color,
        description="The default line color."
    ),
    _Param(
        "lines.marker",
        default="None",
        type=_MarkerType,
        validator=_validate_marker,
        description="The default marker type."
    ),
    _Param(
        "lines.markerfacecolor",
        default="auto",
        type=':mpltype:`color` or "auto"',
        validator=validate_color_or_auto,
        description="The default marker face color; use 'auto' to use 'lines.color'.",
    ),
    _Param(
        "lines.markeredgecolor",
        default="auto",
        type=':mpltype:`color` or "auto"',
        validator=validate_color_or_auto,
        description="The default marker edge color; use 'auto' to use 'lines.color'."
    ),
    _Param(
        "lines.markeredgewidth",
        default=1.0,
        type=float,
        validator=validate_float,
        description="The default width of the marker edge stroke, in points."
    ),
    _Param(
        "lines.markersize",
        default=6.0,
        type=float,
        validator=validate_float,
        description="The default marker size, in points."
    ),
    _Param(
        "lines.dash_joinstyle",
        default="round",
        type=JoinStyle,
        validator=JoinStyle,
        description="The join style used where dashed line segments meet."
    ),
    _Param(
        "lines.dash_capstyle",
        default="butt",
        type=CapStyle,
        validator=CapStyle,
        description="The cap style used at the ends of dashed line segments."
    ),
    _Param(
        "lines.solid_joinstyle",
        default="round",
        type=JoinStyle,
        validator=JoinStyle,
        description="The join style used where solid line segments meet."
    ),
    _Param(
        "lines.solid_capstyle",
        default="projecting",
        type=CapStyle,
        validator=CapStyle,
        description="The cap style used at the ends of solid lines."
    ),
    _Param(
        "lines.antialiased",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to render lines with antialiasing."
    ),
    _Param(
        "lines.dashed_pattern",
        default=[3.7, 1.6],
        type=list[float],
        validator=validate_floatlist,
        description="The dash pattern for linestyle 'dashed'."
    ),
    _Param(
        "lines.dashdot_pattern",
        default=[6.4, 1.6, 1.0, 1.6],
        type=list[float],
        validator=validate_floatlist,
        description="The dash pattern for linestyle 'dashdot'."
    ),
    _Param(
        "lines.dotted_pattern",
        default=[1.0, 1.65],
        type=list[float],
        validator=validate_floatlist,
        description="The dash pattern for linestyle 'dotted'."
    ),
    _Param(
        "lines.scale_dashes",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether dash lengths are scaled by the line width."
    ),
    _Param(
        "markers.fillstyle",
        default="full",
        type=Literal["full", "left", "right", "bottom", "top", "none"],
        validator=validate_fillstyle,
        description="The marker fill style."
    ),
    _Section("Patches"),
    _Param(
        "patch.linewidth",
        default=1.0,
        type=float,
        validator=validate_float,
        description="The patch edge width, in points."
    ),
    _Param(
        "patch.facecolor",
        default="C0",
        type=':mpltype:`color`',
        validator=validate_color,
        description="The patch face color."
    ),
    _Param(
        "patch.edgecolor",
        default="black",
        type=':mpltype:`color`',
        validator=validate_color,
        description='By default, Patches and Collections do not draw edges. This value '
                    'is only used if facecolor is "none" (an Artist without facecolor '
                    'and edgecolor would be invisible)  or if patch.force_edgecolor '
                    'is True.'
    ),
    _Param(
        "patch.force_edgecolor",
        default=False,
        type=bool,
        validator=validate_bool,
        description="By default, Patches and Collections do not draw edges. Set this "
                    "to True to draw edges with patch.edgecolor as the default "
                    "edgecolor. This is mainly relevant for styles."
    ),
    _Param(
        "patch.antialiased",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to render patches with antialiasing."
    ),
    _Section("Paths"),
    _Param(
        "path.simplify",
        default=True,
        type=bool,
        validator=validate_bool,
        description='When True, simplify paths by removing "invisible" points to '
                    'reduce file size and increase rendering speed',
    ),
    _Param(
        "path.simplify_threshold",
        default=0.111111111111,
        type=float,
        validator=_validate_greaterequal0_lessequal1,
        description="The threshold of similarity below which vertices will be removed "
                    "in the simplification process."
    ),
    _Param(
        "path.snap",
        default=True,
        type=bool,
        validator=validate_bool,
        description="When True, rectilinear axis-aligned paths will be snapped to the "
                    "nearest pixel when certain criteria are met. When False, paths "
                    "will never be snapped."
    ),
    _Param(
        "path.sketch",
        default=None,
        type=tuple[float, float, float] | None,
        validator=validate_sketch,
        description="May be None, or a tuple of the form:"
                    "path.sketch: (scale, length, randomness)"
                    "- *scale* is the amplitude of the wiggle perpendicular to the line"
                    "  (in pixels)."
                    "- *length* is the length of the wiggle along the line (in pixels)."
                    "- *randomness* is the factor by which the length is  randomly "
                    "  scaled."
    ),
    _Param(
        "path.effects",
        default=[],
        type=list,
        validator=validate_anylist
    ),
    _Section("Hatches"),
    _Param("hatch.color", "edge", ':mpltype:`color` or "edge"',
           _validate_color_or_edge, description="The color of hatch strokes."),
    _Param("hatch.linewidth", 1.0, float, validate_float,
           description="The width of hatch strokes, in points."),
    _Section(
        "Font",
        description="The font properties used by `.Text` "
                    "See https://matplotlib.org/stable/api/font_manager_api.html for "
                    "more information on font properties. The 6 font properties used "
                    "for font matching are given below with their default values."
    ),
    _Param("font.family", ["sans-serif"], list[str], validate_stringlist,
           description="A prioritized list of font families to try."),
    _Param("font.style", "normal", Literal["normal", "italic", "oblique"],
           validate_string, description="The default font style."),
    _Param("font.variant", "normal", Literal["normal", "small-caps"], validate_string,
           description="The default font variant."),
    _Param("font.weight", "normal", _FontWeightType, validator=validate_fontweight,
           description="The default font weight."),
    _Param("font.stretch", "normal", _FontStretchType, validator=validate_fontstretch,
           description="The default font stretch."),
    _Param("font.size", 10.0, float, validate_float,
           description="The default font size, in points."),
    _Param(
        "font.serif",
        default=[
            "DejaVu Serif", "Bitstream Vera Serif", "Computer Modern Roman",
            "New Century Schoolbook", "Century Schoolbook L", "Utopia", "ITC Bookman",
            "Bookman", "Nimbus Roman No9 L", "Times New Roman", "Times", "Palatino",
            "Charter", "serif",
        ],
        type=list[str],
        validator=validate_stringlist,
        description='Fonts to be used for the generic "serif" font family '
                    'specifier, in descending priority.'
    ),
    _Param(
        "font.sans-serif",
        default=[
            "DejaVu Sans", "Bitstream Vera Sans", "Computer Modern Sans Serif",
            "Lucida Grande", "Verdana", "Geneva", "Lucid", "Arial", "Helvetica",
            "Avant Garde", "sans-serif",
        ],
        type=list[str],
        validator=validate_stringlist,
        description='Fonts to be used for the generic "sans-serif" font family '
                    'specifier, in descending priority.'
    ),
    _Param(
        "font.cursive",
        default=[
            "Apple Chancery", "Textile", "Zapf Chancery", "Sand", "Script MT", "Felipa",
            "Comic Neue", "Comic Sans MS", "cursive",
        ],
        type=list[str],
        validator=validate_stringlist,
        description='Fonts to be used for the generic "cursive" font family '
                    'specifier, in descending priority.'
    ),
    _Param(
        "font.fantasy",
        default=["Chicago", "Charcoal", "Impact", "Western", "xkcd script", "fantasy"],
        type=list[str],
        validator=validate_stringlist,
        description='Fonts to be used for the generic "fantasy" font family '
                    'specifier, in descending priority.'
    ),
    _Param(
        "font.monospace",
        default=[
            "DejaVu Sans Mono", "Bitstream Vera Sans Mono",
            "Computer Modern Typewriter", "Andale Mono", "Nimbus Mono L", "Courier New",
            "Courier", "Fixed", "Terminal", "monospace",
        ],
        type=list[str],
        validator=validate_stringlist,
        description='Fonts to be used for the generic "monospace" font family '
                    'specifier, in descending priority.'
    ),
    _Param(
        "font.enable_last_resort",
        default=True,
        type=bool,
        validator=validate_bool,
        description="If True, then Unicode Consortium's Last Resort font will be "
                    "appended to all font selections. This ensures that there will "
                    "always be a glyph displayed."
    ),
    _Section("Text properties"),
    _Param(
        "text.color",
        default="black",
        type=":mpltype:`color`",
        validator=validate_color,
        description="The default text color."
    ),
    _Param(
        "text.language",
        default=None,
        type=str | None,
        validator=validate_string_or_None,
        description="The language of the text in a format accepted by libraqm, namely "
                    "`a BCP47 language code "
                    "<https://www.w3.org/International/articles/language-tags/>`_. If "
                    "None, then no particular language will be implied, and default "
                    "font settings will be used."
    ),
    _Param(
        "text.hinting",
        default="default",
        type=Literal[
            "default", "no_autohint", "force_autohint", "no_hinting", "auto", "native",
            "either", "none",
        ],
        validator=[
            "default", "no_autohint", "force_autohint", "no_hinting", "auto", "native",
            "either", "none",
        ],
        description="FreeType hinting flag (\"foo\" corresponds to FT_LOAD_FOO); may "
                    "be one of the following (Proprietary Matplotlib-specific synonyms "
                    "are given in parentheses, but their use is discouraged): "
                    "- default: Use the font's native hinter if possible, else "
                    "  FreeType's auto-hinter. (\"either\" is a synonym)."
                    "- no_autohint: Use the font's native hinter if possible, else "
                    "  don't hint. (\"native\" is a synonym.)"
                    "- force_autohint: Use FreeType's auto-hinter. (\"auto\" is a "
                    "  synonym.)"
                    "- no_hinting: Disable hinting. (\"none\" is a synonym.)"
    ),
    _Param(
        "text.hinting_factor",
        default=None,
        type=int | None,
        validator=validate_int_or_None,
        description="[DEPRECATED] This setting has no effect."
    ),
    _Param(
        "text.kerning_factor",
        default=None,
        type=int | None,
        validator=validate_int_or_None,
        description="[DEPRECATED] Specifies the scaling factor for kerning values. "
                    "This is provided solely to allow old test images to remain "
                    "unchanged. Set to 6 to obtain previous behavior. Values other "
                    "than 0 or 6 have no defined meaning."
    ),
    _Param(
        "text.antialiased",
        default=True,
        type=bool,
        validator=validate_bool,
        description="If True (default), the text will be antialiased. This only "
                    "affects raster outputs."
    ),
    _Section("Mathtext and LaTeX"),
    _Param(
        "text.parse_math",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Use mathtext if there is an even number of unescaped dollar signs."

    ),
    _Param(
        "text.usetex",
        default=False,
        type=bool,
        validator=validate_bool,
        description="use latex for all text handling. The following fonts are "
                    "supported through the usual rc parameter settings: "
                    "new century schoolbook, bookman, times, palatino, zapf chancery, "
                    "charter, serif, sans-serif, helvetica, avant garde, courier, "
                    "monospace, computer modern roman, computer modern sans serif, "
                    "computer modern typewriter"
    ),
    _Param(
        "text.latex.engine",
        default="latex",
        type=Literal["latex", "latex+dvipng"],
        validator=["latex", "latex+dvipng"],
        description=(
            "The TeX engine/format to use.  The following values are supported:\n"
            "- 'latex': The classic TeX engine (the current default).  All backends "
            "render TeX's output by parsing the DVI output into glyphs and boxes and "
            "emitting those one by one.\n"
            "- 'latex+dvipng': The same as 'latex', with the exception that Agg-based "
            "backends rely on dvipng to rasterize TeX's output.  This value was the "
            "default up to Matplotlib 3.10."
        )
    ),
    _Param(
        "text.latex.preamble",
        default="",
        type=str,
        validator=validate_string,
        description='IMPROPER USE OF THIS FEATURE WILL LEAD TO LATEX FAILURES AND IS '
                    'THEREFORE UNSUPPORTED. PLEASE DO NOT ASK FOR HELP IF THIS FEATURE '
                    'DOES NOT DO WHAT YOU EXPECT IT TO. text.latex.preamble is a '
                    'single line of LaTeX code that will be passed on to the LaTeX '
                    'system. It may contain any code that is valid for the LaTeX '
                    '"preamble", i.e. between the "\\documentclass" and '
                    '"\\begin{document}" statements. Note that it has to be put on a '
                    'single line, which may become quite long. The following packages '
                    'are always loaded with usetex, so beware of package collisions: '
                    '   color, fix-cm, geometry, graphicx, textcomp. PostScript '
                    '(PSNFSS) font packages may also be loaded, depending on your font '
                    'settings.'
    ),
    _Param(
        "mathtext.fontset",
        default="dejavusans",
        type=Literal["dejavusans", "dejavuserif", "cm", "stix", "stixsans", "custom"],
        validator=["dejavusans", "dejavuserif", "cm", "stix", "stixsans", "custom"],
        description="Should be 'dejavusans' (default), 'dejavuserif', "
                    "'cm' (Computer Modern), 'stix', 'stixsans' or 'custom'"
    ),
    _Param("mathtext.bf", "sans:bold", str, validate_font_properties,
           description="The font config pattern for bold math text."),
    _Param("mathtext.bfit", "sans:italic:bold", str, validate_font_properties,
           description="The font config pattern for bold italic math text."),
    _Param("mathtext.cal", "cursive", str, validate_font_properties,
           description="The font config pattern for calligraphic math text."),
    _Param("mathtext.it", "sans:italic", str, validate_font_properties,
           description="The font config pattern for italic math text."),
    _Param("mathtext.rm", "sans", str, validate_font_properties,
           description="The font config pattern for roman math text."),
    _Param("mathtext.sf", "sans", str, validate_font_properties,
           description="The font config pattern for sans-serif math text."),
    _Param("mathtext.tt", "monospace", str, validate_font_properties,
           description="The font config pattern for monospace math text."),
    _Param(
        "mathtext.fallback",
        default="cm",
        type=Literal["cm", "stix", "stixsans"] | None,
        validator=_validate_mathtext_fallback,
        description="Select fallback font from ['cm' (Computer Modern), 'stix', "
                    "'stixsans'] when a symbol cannot be found in one of the custom "
                    "math fonts. Select 'None' to not perform fallback and replace the "
                    "missing character by a dummy symbol."
    ),
    _Param(
        "mathtext.default",
        default="normal",
        type=Literal[
            "rm", "cal", "bfit", "it", "tt", "sf", "bf", "default", "bb", "frak", "scr",
            "regular", "normal",
        ],
        validator=["rm", "cal", "bfit", "it", "tt", "sf", "bf", "default", "bb", "frak",
                   "scr", "regular", "normal"],
        description=(
           'The default font for math-formatted text. Can be any of the LaTeX font '
           'names, including the special name "regular" for the same font used in '
           'regular text.'),
    ),
    _Section("Images"),
    _Param(
        "image.aspect",
        default="equal",
        type=Literal["equal", "auto"] | float,
        validator=validate_aspect,
        description="The default image aspect ratio."
    ),
    _Param(
        "image.interpolation",
        default="auto",
        type=str,
        validator=validate_string,
        description="The default interpolation method for images; see `~.Axes.imshow` "
                    "for details.",
    ),
    _Param(
        "image.interpolation_stage",
        default="auto",
        type=Literal["auto", "data", "rgba"],
        validator=["auto", "data", "rgba"],
        description="The stage at which image interpolation is applied; "
                    "see `~.Axes.imshow` for details.",
    ),
    _Param(
        "image.cmap",
        default="viridis",
        type="str or Colormap",
        validator=_validate_cmap,
        description="The default colormap."
    ),
    _Param(
        "image.lut",
        default=256,
        type=int,
        validator=validate_int,
        description="The default size of the colormap lookup table. For each colormap, "
                    "this is determined at creation time."
    ),
    _Param(
        "image.origin",
        default="upper",
        type=Literal["upper", "lower"],
        validator=["upper", "lower"],
        description="The default image origin."
    ),
    _Param(
        "image.resample",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to resample images when drawing."
    ),
    _Param(
        "image.composite_image",
        default=True,
        type=bool,
        validator=validate_bool,
        description="When True, all the images on a set of axes are combined into a "
                    "single composite image before saving a figure as a vector "
                    "graphics file, such as a PDF."
    ),
    _Param(
        "pcolor.shading",
        default="auto",
        type=Literal["auto", "flat", "nearest", "gouraud"],
        validator=["auto", "flat", "nearest", "gouraud"],
        description="The default shading mode for `~.Axes.pcolor` and "
                    "`~.Axes.pcolormesh`."
    ),
    _Param(
        "pcolormesh.snap",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to snap the mesh to pixel boundaries. This is provided "
                    "solely to allow old test images to remain unchanged. Set to False "
                    "to obtain the previous behavior."
    ),
    _Section(
        "Contour plots",
        description="Default settings for `~.Axes.contour` / `~.Axes.contourf`. "
                    "See the description of its parameters for details."
    ),

    _Param(
        "contour.negative_linestyle",
        default="dashed",
        type=":mpltype:`linestyle`",
        validator=_validate_linestyle,
        description="The line style for negative contours, if *linestyle* is None "
                    "and no color is specified."
    ),
    _Param(
        "contour.corner_mask",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Enable/disable corner masking. See the *corner_mask* parameter "
                    "of `~.Axes.contour` for details."
    ),
    _Param(
        "contour.linewidth",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="Size of the contour line widths. If None, falls back to "
                    '"lines.linewidth".'
    ),
    _Param(
        "contour.algorithm",
        default="mpl2014",
        type=Literal["mpl2005", "mpl2014", "serial", "threaded"],
        validator=["mpl2005", "mpl2014", "serial", "threaded"],
        description="The contouring algorithm used to calculate the contour lines."
    ),
    _Section("Errorbar plots"),
    _Param(
        "errorbar.capsize",
        default=0.0,
        type=float,
        validator=validate_float,
        description="The length of error bar caps, in pixels."
    ),
    _Param(
        "errorbar.capthick",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="The thickness of error bar caps, in points."),
    _Param(
        "errorbar.elinewidth",
        default=None,
        type=float | None,
        validator=validate_float_or_None,
        description="The line width of the error bar lines, in points."
    ),
    _Section("Histogram plots"),
    _Param(
        "hist.bins",
        default=10,
        type=int | list[float] | Literal[
            "auto", "sturges", "fd", "doane", "scott", "rice", "sqrt"
        ],
        validator=validate_hist_bins,
        description="The default histogram bins. An integer specifies a fixed number "
                    "of bins; a list of floats specifies the bin edges; the strings "
                    "define binning strategies. See also the *bins* parameter in "
                    "`~.Axes.hist`."
    ),
    _Section("Boxplot"),
    _Param("boxplot.notch", False, bool, validate_bool,
           description="Whether to draw notches around the median."),
    _Param("boxplot.vertical", True, bool, validate_bool,
           description="Whether to draw vertical boxplots."),
    _Param("boxplot.whiskers", 1.5, float | tuple[float, float], validate_whiskers,
           description="The whisker length as a multiple of the interquartile range, "
                       "or a (lower, upper) pair."),
    _Param("boxplot.bootstrap", None, int | None, validate_int_or_None,
           description="The number of bootstrap resamples used to estimate boxplot "
                       "notches; None disables bootstrapping."),
    _Param("boxplot.patchartist", False, bool, validate_bool,
           description="Whether boxplots should be drawn as patches instead of line "
                       "artists."),
    _Param("boxplot.showmeans", False, bool, validate_bool,
           description="Whether to draw the mean on boxplots."),
    _Param("boxplot.showcaps", True, bool, validate_bool,
           description="Whether to draw caps on the whiskers."),
    _Param("boxplot.showbox", True, bool, validate_bool,
           description="Whether to draw the box around the quartiles."),
    _Param("boxplot.showfliers", True, bool, validate_bool,
           description="Whether to draw flier markers for outliers."),
    _Param("boxplot.meanline", False, bool, validate_bool,
           description="Whether to draw the mean as a line instead of a marker."),
    _Param("boxplot.flierprops.color", "black", ":mpltype:`color`", validate_color,
           description="The color of the flier markers."),
    _Param("boxplot.flierprops.marker", "o", _MarkerType, _validate_marker,
           description="The marker style of flier markers."),
    _Param("boxplot.flierprops.markerfacecolor", "none",
           ':mpltype:`color` or "auto"', validate_color_or_auto,
           description="The face color of flier markers."),
    _Param("boxplot.flierprops.markeredgecolor", "black", ':mpltype:`color`',
           validate_color, description="The edge color of flier markers."),
    _Param("boxplot.flierprops.markeredgewidth", 1.0, float, validate_float,
           description="The width of the flier marker edge, in points."),
    _Param("boxplot.flierprops.markersize", 6.0, float, validate_float,
           description="The flier marker size, in points."),
    _Param("boxplot.flierprops.linestyle", "none", ":mpltype:`linestyle`",
           _validate_linestyle, description="The line style of flier markers."),
    _Param("boxplot.flierprops.linewidth", 1.0, float, validate_float,
           description="The line width of flier markers, in points."),
    _Param("boxplot.boxprops.color", "black", ':mpltype:`color`', validate_color,
           description="The box outline color."),
    _Param("boxplot.boxprops.linewidth", 1.0, float, validate_float,
           description="The box outline width, in points."),
    _Param("boxplot.boxprops.linestyle", "-", ":mpltype:`linestyle`",
           _validate_linestyle, description="The box outline style."),
    _Param("boxplot.whiskerprops.color", "black", ':mpltype:`color`', validate_color,
           description="The whisker line color."),
    _Param("boxplot.whiskerprops.linewidth", 1.0, float, validate_float,
           description="The whisker line width, in points."),
    _Param("boxplot.whiskerprops.linestyle", "-", ":mpltype:`linestyle`",
           _validate_linestyle, description="The whisker line style."),
    _Param("boxplot.capprops.color", "black", ':mpltype:`color`', validate_color,
           description="The cap line color."),
    _Param("boxplot.capprops.linewidth", 1.0, float, validate_float,
           description="The cap line width, in points."),
    _Param("boxplot.capprops.linestyle", "-", ":mpltype:`linestyle`",
           _validate_linestyle, description="The cap line style."),
    _Param("boxplot.medianprops.color", "C1", ':mpltype:`color`', validate_color,
           description="The median line color."),
    _Param("boxplot.medianprops.linewidth", 1.0, float, validate_float,
           description="The median line width, in points."),
    _Param("boxplot.medianprops.linestyle", "-", ":mpltype:`linestyle`",
           _validate_linestyle, description="The median line style."),
    _Param("boxplot.meanprops.color", "C2", ':mpltype:`color`', validate_color,
           description="The mean marker or line color."),
    _Param("boxplot.meanprops.marker", "^", _MarkerType, _validate_marker,
           description="The marker style of the mean marker."),
    _Param("boxplot.meanprops.markerfacecolor", "C2", ':mpltype:`color`',
           validate_color, description="The face color of the mean marker."),
    _Param("boxplot.meanprops.markeredgecolor", "C2", ':mpltype:`color`',
           validate_color, description="The edge color of the mean marker."),
    _Param("boxplot.meanprops.markersize", 6.0, float, validate_float,
           description="The mean marker size, in points."),
    _Param("boxplot.meanprops.linestyle", "--", ":mpltype:`linestyle`",
           _validate_linestyle,
           description="The line style of the mean marker or line."),
    _Param("boxplot.meanprops.linewidth", 1.0, float, validate_float,
           description="The line width of the mean marker or line, in points."),
    _Section("Scatter plots"),
    _Param(
        "scatter.marker",
        default="o",
        type=str | int,
        validator=_validate_marker,
        description="The default marker type for scatter plots."
    ),
    _Param(
        "scatter.edgecolors",
        default="face",
        type=str,
        validator=validate_string,
        description="The default edge color behavior for scatter plots."
    ),
    _Section("Saving figures"),
    _Param(
        "savefig.dpi",
        default="figure",
        type=Literal["figure"] | float,
        validator=validate_dpi,
        description="The output figure DPI, or 'figure' to use the figure DPI."
    ),
    _Param(
        "savefig.facecolor",
        default="auto",
        type=':mpltype:`color` or "auto"',
        validator=validate_color_or_auto,
        description="The figure face color when saving."
    ),
    _Param(
        "savefig.edgecolor",
        default="auto",
        type=':mpltype:`color` or "auto"',
        validator=validate_color_or_auto,
        description="The figure edge color when saving."
    ),
    _Param(
        "savefig.format",
        default="png",
        type=str,
        validator=validate_string,
        description="Fallback file format for`~.Figure.savefig` if no format is "
                    "set explicitly and it also couldn't be inferred from the file "
                    "extension. Valid values are the values that the "
                    "*format* parameter of ``savefig`` accepts."
    ),
    _Param(
        "savefig.bbox",
        default=None,
        type=Literal["tight", "standard"] | None,
        validator=validate_bbox,
        description="Whether to use a tight bounding box or the standard figure box;"
                    "tight is incompatible with animation frames."
    ),
    _Param(
        "savefig.pad_inches",
        default=0.1,
        type=float,
        validator=validate_float,
        description="The padding to use when 'savefig.bbox' is set to 'tight'."
    ),
    _Param(
        "savefig.directory",
        default="~",
        type=str,
        validator=_validate_pathlike,
        description="default directory in savefig dialog, gets updated after "
                    "interactive saves, unless set to the empty string (i.e. the "
                    "current directory); use '.' to start at the current directory but "
                    "update after interactive saves"
    ),
    _Param(
        "savefig.transparent",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether figures are saved with a transparent background."

    ),
    _Param(
        "savefig.orientation",
        default="portrait",
        type=Literal["landscape", "portrait"],
        validator=["landscape", "portrait"],
        description="The page orientation for saved figures, for PostScript output "
                    "only."
    ),
    _Section("Backends"),
    _Param("backend", None, None, validate_backend),
    _Param(
        "backend_fallback",
        default=True,
        type=bool,
        validator=validate_bool,
        description="If you are running pyplot inside a GUI and your backend choice "
                    "conflicts, we will automatically try to find a compatible one for "
                    "you if backend_fallback is True"
    ),
    _Param(
        "interactive",
        default=False,
        type=bool,
        validator=validate_bool,
    ),
    _Param(
        "toolbar",
        default="toolbar2",
        type=Literal["None", "toolbar2", "toolmanager"],
        validator=_validate_toolbar,
        description="{None, toolbar2, toolmanager}"
    ),
    _Subsection("AGG rendering"),
    _Param(
        "agg.path.chunksize",
        default=0,
        type=int,
        validator=validate_int,
        description="0 to disable; values in the range 10000 to 100000 can improve "
                    "speed slightly and prevent an Agg rendering failure when plotting "
                    "very large data sets, especially if they are very gappy. It may "
                    "cause minor artifacts, though. A value of 20000 is probably a "
                    "good starting point."
    ),
    _Subsection("macOS backend parameters"),
    _Param(
        "macos.app_icon",
        default="system",
        type=Literal["system", "light", "dark"],
        validator=["system", "light", "dark"],
        description="Whether the application icon uses a light or dark style; "
                    "'system' uses 'Appearance' from System Settings."
    ),
    _Param(
        "macos.appearance",
        default="system",
        type=Literal["system", "light", "dark"],
        validator=["system", "light", "dark"],
        description="Whether windows and controls use a light or dark appearance; "
                    "'system' uses 'Appearance' from System Settings."
    ),
    _Param(
        "macos.window_mode",
        default="system",
        type=Literal["system", "tab", "window"],
        validator=["system", "tab", "window"],
        description="How to open new figures: 'system', 'tab', or 'window'; "
                    "'system' uses 'Prefer tabs...' from System Settings."
    ),
    _Subsection("macOS X backend parameters"),
    _Param(
        "macosx.window_mode",
        default="system",
        type=Literal["system", "tab", "window"],
        validator=["system", "tab", "window"],
        description="How to open new figures: 'system', 'tab', or 'window'; "
                    "'system' uses the macOS system preferences."
    ),
    _Subsection("Tk backend"),
    _Param(
        "tk.window_focus",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether TkAgg should keep shell focus after opening a figure."
    ),
    _Subsection("PS backend"),
    _Param(
        "ps.papersize",
        default="letter",
        type=Literal[
            "figure", "letter", "legal", "ledger",
            "A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10",
            "B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10",
        ],
        validator=_ignorecase(
            ["figure", "letter", "legal", "ledger",
             *[f"{ab}{i}" for ab in "ab" for i in range(11)],
             ],
        ),
        description="The default PostScript paper size."
    ),
    _Param(
        "ps.useafm",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to use AFM fonts, which typically produces smaller files."
    ),
    _Param(
        "ps.usedistiller",
        default=None,
        type=Literal["ghostscript", "xpdf"] | None,
        validator=validate_ps_distiller,
        description="{ghostscript, xpdf, None} Experimental: may produce smaller "
                    "files. xpdf intended for production of publication quality files, "
                    "but requires ghostscript, xpdf and ps2eps"
    ),
    _Param(
        "ps.distiller.res",
        default=6000,
        type=int,
        validator=validate_int,
        description="The resolution, in DPI, used by the PostScript distiller."
    ),
    _Param(
        "ps.fonttype",
        default=3,
        type=Literal[3, 42],
        # "type3" or "truetype" are supported as inputs but normalized to 3 and 42
        validator=validate_fonttype,
        description="Output Type 3 (Type3) or Type 42 (TrueType)"
    ),
    _Subsection("PDF backend"),
    _Param(
        "pdf.compression",
        default=6,
        type=int,
        validator=validate_int,
        description="The PDF compression level between 0 (compression disabled) and "
                    "9 (maximal compression)."
    ),
    _Param(
        "pdf.fonttype",
        default=3,
        type=Literal[3, 42],
        # "type3" or "truetype" are supported as inputs but normalized to 3 and 42
        validator=validate_fonttype,
        description="Output Type 3 (Type3) or Type 42 (TrueType)"
    ),
    _Param(
        "pdf.use14corefonts",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to only use the Base 14 fonts defined by the PDF "
                    "specification. If False, fonts are embedded into the PDF."
    ),
    _Param(
        "pdf.inheritcolor",
        default=False,
        type=bool,
        validator=validate_bool,
    ),
    _Subsection("SVG backend"),
    _Param(
        "svg.image_inline",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to write raster image data directly into the SVG file."
    ),
    _Param(
        "svg.fonttype",
        default="path",
        type=Literal["none", "path"],
        validator=["none", "path"],
        description=(
            "How to handle SVG fonts: 'path' embeds characters as paths and is "
            "supported by most SVG renderers; 'none' assumes the fonts are installed "
            "on the machine where the SVG is viewed."
        )
    ),
    _Param(
        "svg.hashsalt",
        default=None,
        type=str | None,
        validator=validate_string_or_None,
        description="If not None, use this string as the hash salt instead of uuid4."
    ),
    _Param(
        "svg.id",
        default=None,
        type=str | None,
        validator=validate_string_or_None,
        description="If not None, use this string as the value for the ``id`` "
                    "attribute in the top ``<svg>`` tag."
    ),
    _Subsection("PGF backend"),
    _Param(
        "pgf.rcfonts",
        default=True,
        type=bool,
        validator=validate_bool,
        description="Whether to copy font settings from rcParams into PGF output."
    ),
    _Param(
        "pgf.preamble",
        default="",
        type=str,
        validator=validate_string,
        description="See 'text.latex.preamble' for documentation."
    ),
    _Param(
        "pgf.texsystem",
        default="xelatex",
        type=Literal["xelatex", "lualatex", "pdflatex"],
        validator=["xelatex", "lualatex", "pdflatex"],
        description="The TeX engine to use for PGF output."
    ),
    _Subsection("Webagg backend"),
    _Param(
        "webagg.port",
        default=8988,
        type=int,
        validator=validate_int,
        description="The server port in the WebAgg backend."
    ),
    _Param(
        "webagg.address",
        default="127.0.0.1",
        type=str,
        validator=validate_string,
        description="The server address in the WebAgg backend."
    ),
    _Param(
        "webagg.port_retries",
        default=50,
        type=int,
        validator=validate_int,
        description="If webagg.port is unavailable, a number of other random ports "
                    "will be tried until one that is available is found."
    ),
    _Param(
        "webagg.open_in_browser",
        default=True,
        type=bool,
        validator=validate_bool,
        description="When True, open the web browser to the plot that is shown."
    ),
    _Section(
        "Interactive keymaps",
        description="Default key mappings for interactive navigation. See "
                    ":ref:`key-event-handling`."
    ),
    _Param(
        "keymap.fullscreen",
        default=["f", "ctrl+f"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for toggling fullscreen mode."
    ),
    _Param(
        "keymap.home",
        default=["h", "r", "home"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for resetting the view."
    ),
    _Param(
        "keymap.back",
        default=["left", "c", "backspace", "MouseButton.BACK"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for moving backward in the view history."
    ),
    _Param(
        "keymap.forward",
        default=["right", "v", "MouseButton.FORWARD"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for moving forward in the view history."
    ),
    _Param(
        "keymap.pan",
        default=["p"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for panning the view."
    ),
    _Param(
        "keymap.zoom",
        default=["o"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for zooming the view."
    ),
    _Param(
        "keymap.save",
        default=["s", "ctrl+s"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for saving the current figure."
    ),
    _Param(
        "keymap.help",
        default=["f1"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for showing help about active tools."
    ),
    _Param(
        "keymap.quit",
        default=["ctrl+w", "cmd+w", "q"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for closing the current figure."
    ),
    _Param(
        "keymap.quit_all",
        default=[],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for closing all figures."
    ),
    _Param(
        "keymap.grid",
        default=["g"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for toggling the major grid in the "
                    "current axes."
    ),
    _Param(
        "keymap.grid_minor",
        default=["G"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for toggling the minor grid in the "
                    "current axes."
    ),
    _Param(
        "keymap.yscale",
        default=["l"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for toggling the y-axis scale between "
                    "log and linear."
    ),
    _Param(
        "keymap.xscale",
        default=["k", "L"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for toggling the x-axis scale between "
                    "log and linear."
    ),
    _Param(
        "keymap.copy",
        default=["ctrl+c", "cmd+c"],
        type=list[str],
        validator=validate_stringlist,
        description="The keyboard shortcuts for copying the figure to the clipboard."
    ),
    _Section("Animation"),
    _Param(
        "animation.html",
        default="auto",
        type=Literal["auto", "html5", "jshtml", "none"],
        validator=["auto", "html5", "jshtml", "none"],
        description="How to display animations as HTML in IPython notebooks:\n"
                    "- 'auto' picks the best available option\n"
                    "- 'html5' uses HTML5 video tag\n"
                    "- 'jshtml' creates a JavaScript animation\n"
                    "- 'none' displays nothing"
    ),
    _Param(
        "animation.writer",
        default="ffmpeg",
        type=str,
        validator=validate_string,
        description="The MovieWriter backend."
    ),
    _Param(
        "animation.codec",
        default="h264",
        type=str,
        validator=validate_string,
        description="The codec for writing movies."
    ),
    _Param(
        "animation.bitrate",
        default=-1,
        type=int,
        validator=validate_int,
        description="The animation bitrate; -1 lets the utility choose automatically."
    ),
    _Param("animation.frame_format", "png",
           type=Literal[
               "png", "jpeg", "tiff", "raw", "rgba", "ppm", "sgi", "bmp", "pbm", "svg",
           ],
           validator=[
               "png", "jpeg", "tiff", "raw", "rgba", "ppm", "sgi", "bmp", "pbm", "svg",
           ],
           description="The file format of temporary files for rendering animation "
                       "frames."
           ),
    _Param(
        "animation.ffmpeg_path",
        default="ffmpeg",
        type=str,
        validator=_validate_pathlike,
        description="Path to ffmpeg binary.  Unqualified paths are resolved by "
                    "subprocess.Popen."
    ),
    _Param(
        "animation.ffmpeg_args",
        default=[],
        type=list[str],
        validator=validate_stringlist,
        description="Additional arguments to pass to ffmpeg."
    ),
    _Param(
        "animation.convert_path",
        default="convert",
        type=str,
        validator=_validate_pathlike,
        description="Path to ImageMagick's ``convert`` binary.  Unqualified paths are "
                    "resolved by subprocess.Popen, except that on Windows, we look up "
                    "an install of ImageMagick in the registry (as convert is also the "
                    "name of a system tool)."
    ),
    _Param(
        "animation.convert_args",
        default=["-layers", "OptimizePlus"],
        type=list[str],
        validator=validate_stringlist,
        description="Additional arguments to pass to ``convert``."
    ),
    _Param(
        "animation.embed_limit",
        default=20.0,
        type=float,
        validator=validate_float,
        description="The maximum Base64-encoded animation size, in MB, for HTML "
                    "output such as IPython notebooks."
    ),
    _Section("Other"),
    _Param(
        "_internal.classic_mode",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether classic Matplotlib defaults are enabled. This is mainly "
                    "for backward compatibility in testing contexts."
    ),
    _Param(
        "docstring.hardcopy",
        default=False,
        type=bool,
        validator=validate_bool,
        description="Whether to generate hardcopy docstrings."
    ),
    _Param(
        "timezone",
        default="UTC",
        type=str,
        validator=validate_string,
        description="a pytz timezone string, e.g., US/Central or Europe/Paris"
    ),
]


def _params_list():
    return [elem for elem in _DEFINITION if isinstance(elem, _Param)]

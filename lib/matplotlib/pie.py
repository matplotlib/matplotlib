from matplotlib import cbook
from .artist import _CompoundArtist


class Pie(_CompoundArtist):
    """
    Compound Artist representing a pie chart.

    .. versionadded:: 3.12

    Attributes
    ----------
    wedges : list of `~matplotlib.patches.Wedge`
        The artists of the pie wedges.

    values : `numpy.ndarray`
        The data that the pie is based on.

    fracs : `numpy.ndarray`
        The fraction of the pie that each wedge represents.

    texts : list of list of `~matplotlib.text.Text`
        The artists of any labels on the pie wedges. Each inner list has one
        text label per wedge.
    """

    def __init__(self, wedges, values, normalize, shadows=None):
        """
        Parameters
        ----------
        wedges : list of `~matplotlib.patches.Wedge`
            The artists of the pie wedges.
        values : `numpy.ndarray`
            The data that the pie is based on.
        normalize : bool, default: True
            Whether the pie slices are normalized to sum to 1.
        shadows : list of `~matplotlib.patches.Shadow`, optional
            Shadow patches associated with the wedges.
        """
        super().__init__()
        self.set_clip_on(False)
        self.wedges = wedges
        self._texts = []
        self._values = values
        self._normalize = normalize
        self._shadows = list(shadows) if shadows else []

    @property
    def texts(self):
        # Only return non-empty sublists.  An empty sublist may have been added
        # for backwards compatibility of the Axes.pie return value (see __getitem__).
        return [t_list for t_list in self._texts if t_list]

    @property
    def values(self):
        result = self._values.copy()
        result.flags.writeable = False
        return result

    @property
    def fracs(self):
        if self._normalize:
            result = self._values / self._values.sum()
        else:
            result = self._values

        result.flags.writeable = False
        return result

    def add_texts(self, texts):
        """Add a list of `~matplotlib.text.Text` objects to the pie artist."""
        self._texts.append(texts)
        for t in texts:
            self._adopt_child(t)

    def remove(self):
        # docstring inherited
        if self.axes is not None:
            self.axes._deprecated_sublist_owners.discard(self)
        super().remove()

    def _get_deprecated_axes_sublist_children(self):
        # Before 3.12, Axes.pie added these artists to the Axes directly, so they
        # appeared in Axes.patches and Axes.texts.  `.ArtistList` still includes
        # them, with a deprecation warning.  The order matches the old one: each
        # wedge followed by its shadow, then the labels.
        if self._shadows:
            patches = [p for pair in zip(self.wedges, self._shadows) for p in pair]
        else:
            patches = list(self.wedges)
        return [*patches, *cbook.flatten(self._texts)]

    def __getitem__(self, key):
        # needed to support unpacking into a tuple for backward compatibility of the
        # Axes.pie return value
        return (self.wedges, *self._texts)[key]

    def get_children(self):
        """Return the Artists contained by the pie."""
        return [*self._shadows, *self.wedges, *cbook.flatten(self._texts)]

    def _get_legend_handles(self):
        """Return the artists to be used as legend handles."""
        return list(self.wedges)

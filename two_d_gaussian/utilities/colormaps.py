import matplotlib as mpl
import matplotlib.pyplot

def get_color_map(color_map_name='hsv'):
    """Get a colormap by name."""
    try:
        # Get the colormap and ensure it's callable
        cmap = mpl.pyplot.get_cmap(color_map_name)
        if not callable(cmap):
            raise ValueError(f"Colormap '{color_map_name}' is not callable")
        return cmap
    except (ValueError, AttributeError) as e:
        import warnings
        warnings.warn(f"Error with colormap '{color_map_name}': {str(e)}. Using 'hsv' as default.")
        return mpl.pyplot.get_cmap('hsv') 
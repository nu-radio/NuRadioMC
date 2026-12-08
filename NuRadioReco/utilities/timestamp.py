from astropy.time import Time

def iso_to_unix(timestamp):
    """
    Convert an iso timestamp to a Unix timestamp.

    Parameters
    ----------
    timestamp : str
        Timestamp in iso format (isot), interpreted as UTC.

    Returns
    -------
    float
        Unix timestamp.
    """
    return Time(timestamp, format="isot", scale="utc").unix


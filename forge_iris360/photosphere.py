# Iris 360 support for Forge Neo
# The Photo Sphere metadata (Google's GPano XMP) that makes 360 viewers open a picture as a panorama.

XMP_KEY = "XML:com.adobe.xmp"  # the PNG text chunk that holds XMP


def xmp(width: int, height: int) -> str:
    fields = {
        "ProjectionType": "equirectangular", "UsePanoramaViewer": "True",
        "FullPanoWidthPixels": width, "FullPanoHeightPixels": height,
        "CroppedAreaImageWidthPixels": width, "CroppedAreaImageHeightPixels": height,
        "CroppedAreaLeftPixels": 0, "CroppedAreaTopPixels": 0,
    }
    body = "".join(f"<GPano:{key}>{value}</GPano:{key}>" for key, value in fields.items())
    # the byte order mark is part of XMP's packet header; it also makes Pillow write the chunk as iTXt, as XMP needs
    return ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
            f'xmlns:GPano="http://ns.google.com/photos/1.0/panorama/">{body}</rdf:Description></rdf:RDF>'
            '</x:xmpmeta><?xpacket end="w"?>')

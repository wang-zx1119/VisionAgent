"""Prepare compact views from the official COLMAP Gerrard Hall release archive."""
import argparse
import struct
import zipfile
import zlib
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


def archive_images(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if "/images/" in name and name.lower().endswith((".jpg",".jpeg")):
                    if archive.getinfo(name).file_size>20_000_000:
                        raise ValueError("Reference image exceeds the source size limit.")
                    yield name,archive.read(name)
        return
    # A resumed download can contain complete entries before its central directory.
    # Local sizes and CRCs are verified before any image is accepted.
    with path.open("rb") as stream:
        while len(header := stream.read(30)) == 30:
            signature,_,flags,method,_,_,crc,size,raw_size,name_size,extra_size = struct.unpack("<4s5H3I2H",header)
            if signature != b"PK\x03\x04" or flags & 9:
                break
            name = stream.read(name_size).decode("utf-8",errors="replace")
            stream.seek(extra_size,1)
            if "/images/" not in name or not name.lower().endswith((".jpg",".jpeg")):
                stream.seek(size,1)
                continue
            if not 0<size<=20_000_000 or raw_size>20_000_000:
                raise ValueError("Invalid entry size in reference dataset.")
            packed = stream.read(size)
            if len(packed)!=size:
                break
            data = zlib.decompressobj(-15).decompress(packed,raw_size+1) if method==8 else packed
            if len(data)!=raw_size or zlib.crc32(data)!=crc:
                raise ValueError("Reference image checksum mismatch.")
            yield name,data


def prepare(path,indices):
    root=Path("var/fixtures")
    root.mkdir(parents=True,exist_ok=True)
    matches={}
    for index,(name,data) in enumerate(archive_images(path)):
        if index in indices:
            matches[index]=(name,data)
        if len(matches)==len(indices):
            break
    if len(matches)!=len(indices):
        raise ValueError("Archive has too few complete image entries.")
    for slot,index in enumerate(indices,start=1):
        name,data=matches[index]
        with Image.open(BytesIO(data)) as source:
            image=ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1400,1400))
            image.save(root/f"view-{slot}.jpg",quality=93,exif=source.info.get("exif",b""))
        print(slot,index,name)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--indices",type=int,nargs="+",default=[0,1,2,3,4])
    args=parser.parse_args()
    prepare(args.archive,args.indices)

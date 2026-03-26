#!/bin/sh

rm hands_on.zip
cp hands_on.html hands_on
zip -r -0 hands_on.zip hands_on/
exit 0
